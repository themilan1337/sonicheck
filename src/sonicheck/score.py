"""Score how well an extracted sound dimension follows the data it was declared to follow.

Everything here works on a `Series` (times and measured values) and on the declared
`Channel`; it never touches audio, so it is tested without a browser.

Terms
  expected   the value the declared mapping assigns to the data at that audio time
  domain     log2 of the value when the declared scale is "log", the value itself otherwise
  calibration how the measurement is allowed to differ from the declared parameter
     none    measurement must equal the declared value (pitch in Hz, tempo in events/s, FM peak
             deviation in Hz)
     scale   one free gain (loudness: RMS = k * gain; k depends on the waveform); in the log
             domain a free offset
     affine  free gain and offset (brightness: the spectral centroid is not the FM index)
  nrmse      RMS residual after calibration, divided by the calibrated span of the declared
             output range, so 0.05 means "typically 5 percent of the full output range off"

Time: data sample i sounds at audio time start + (end - start) * i / (n - 1), from the page's
declared `time` block. A measurement is compared with the expected value at the same audio time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage

from .extract import Series
from .mapping import Channel, Mapping

CALIBRATION = {
    "pitch": "none",
    "tempo": "none",
    "fm_depth": "none",
    "fm_carrier": "none",
    "loudness": "scale",
    "brightness": "affine",
}
# Dimensions whose resolution is finer than one data month (clicks are not).
MONTHLY_RESOLUTION = {
    "pitch": True,
    "loudness": True,
    "brightness": True,
    "tempo": False,
    "fm_depth": True,
    "fm_carrier": True,
}


@dataclass(frozen=True)
class Thresholds:
    """All thresholds in one place, each set from the tolerance it means (README, "Thresholds").
    Most were set before looking at the broken pages; three were changed after a first look
    (the affine nrmse limit, the delay-change limit and the 1.5 delay-gain factor; README,
    Decisions 7), and the order of reasons was also settled then (Decisions 8), so the
    twelve-page run checks the build and is not a blind test."""

    spearman_min: float = 0.95  # signed rank correlation with the data, polarity applied
    pearson_min: float = 0.95  # signed linear correlation with the expected value, in the domain
    nrmse_max: float = 0.05  # none / scale calibration
    nrmse_affine_max: float = 0.08  # affine calibration (centroid is only roughly linear in index)
    coverage_min: float = 0.80  # share of frames in the audio span with a valid measurement
    response_min: float = 0.25  # absolute dims: measured spread / expected spread
    relative_variation_min: float = 0.10  # relative dims: (p95 - p5) / median, or log2(1.10)
    monotone_min: float = 0.95  # 12-month steps of the trend that go the expected way
    detail_corr_min: float = 0.80  # month-to-month detail vs data detail (after removing trend)
    lag_tol_s: float = 0.15  # constant delay allowed
    lag_tol_tempo_s: float = 0.50  # tempo is only defined once per inter-onset interval
    lag_drift_tol_s: float = 0.50  # change of delay across the record allowed (pitch, tempo)
    detail_lag_search_s: float = 0.42  # relative dims: half a seasonal cycle (0.85 s) either way
    detail_lag_drift_tol_s: float = 0.30  # change of delay across the record allowed (detail based)
    detail_lag_gain: float = 0.10  # detail correlation must rise this much at the best delay
    lag_search_s: float = 8.0
    lag_segments: int = 5
    window_s: float = 5.0  # drift windows
    window_hop_s: float = 2.5
    drift_nrmse: float = 0.10  # a window is flagged when its nrmse exceeds this
    stuck_ratio: float = 0.10  # window is "stuck" if measured spread < 10 % of expected spread
    stuck_min_s: float = 6.0  # stuck stretch (merged windows) that counts as saturation
    min_window_points: int = 4
    time_gain: float = 1.5  # allowing a delay must cut the error by this factor to blame time
    # Isolated outlier frames (loudness, brightness only). A spectral-centroid or RMS frame that
    # differs from the median of its 9 neighbours by more than half of the series' own p95-p5
    # range is a click, not a response. Frames within 1 frame of it are dropped too (a click spans
    # about 4 frames of 2048 samples at hop 512). More than 2 % dropped frames means the
    # measurement is noisy, not clicked, so nothing is dropped.
    outlier_window_frames: int = 9
    outlier_range_frac: float = 0.5
    outlier_dilate_frames: int = 1
    outlier_max_share: float = 0.02


DEFAULT = Thresholds()


@dataclass
class Check:
    name: str
    value: float | None
    threshold: str
    passed: bool | None  # None = not evaluated (value is None too)
    note: str = ""


@dataclass
class DriftWindow:
    audio_start_s: float
    audio_end_s: float
    data_start: float  # decimal date at the window start
    data_end: float
    nrmse: float
    stuck: bool
    expected_mean: float
    measured_mean: float


@dataclass
class ChannelReport:
    channel_id: str
    dimension: str
    unit: str
    scale: str
    polarity: str
    calibration: str
    passed: bool
    primary_reason: str | None
    failures: list[str]
    reason_text: str
    checks: list[Check]
    calibration_params: dict
    lag_s: float
    segment_lags_s: list[float]
    drift_windows: list[DriftWindow]
    coverage: float
    n_points: int
    diagnosis: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------------


def _domain(ch: Channel, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if ch.scale == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, np.log2(np.where(x > 0, x, 1.0)), np.nan)
    return x


def expected_at(ch: Channel, data: np.ndarray, mapping: Mapping, t: np.ndarray) -> np.ndarray:
    """Declared value of the sound parameter at audio times `t` (data held at both ends)."""
    ts = mapping.time.sample_times(len(data))
    return ch.to_output(np.interp(t, ts, data))


def data_at(data: np.ndarray, mapping: Mapping, t: np.ndarray) -> np.ndarray:
    return np.interp(t, mapping.time.sample_times(len(data)), data)


def calibrate(mode: str, scale: str, x: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return (calibrated expected values, parameters) so that x ~ calibrated expected."""
    if mode == "none":
        return e, {}
    if mode == "scale":
        if scale == "log":
            c = float(np.median(x - e))
            return e + c, {"offset_log2": c}
        denom = float(np.dot(e, e))
        k = float(np.dot(x, e) / denom) if denom > 0 else 1.0
        return k * e, {"gain": k}
    a = np.vstack([np.ones_like(e), e]).T
    coef, *_ = np.linalg.lstsq(a, x, rcond=None)
    return coef[0] + coef[1] * e, {"offset": float(coef[0]), "gain": float(coef[1])}


def _calibrated_span(ch: Channel, mode: str, params: dict) -> float:
    lo, hi = ch.output_range
    span = abs(_domain(ch, np.array([hi]))[0] - _domain(ch, np.array([lo]))[0])
    if mode == "scale" and ch.scale != "log":
        span *= abs(params.get("gain", 1.0))
    if mode == "affine":
        span *= abs(params.get("gain", 1.0))
    return float(span)


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(len(a))
    # average ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return pearson(_rank(a), _rank(b))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def drop_isolated_outliers(x: np.ndarray, th: Thresholds = DEFAULT) -> np.ndarray:
    """Boolean mask of frames to drop: isolated clicks, not a noisy measurement.

    A frame is an outlier when it differs from the median of its `outlier_window_frames`
    neighbours by more than `outlier_range_frac` of the series' p95-p5 range. The mask is dilated
    by `outlier_dilate_frames`. If more than `outlier_max_share` of the frames would be dropped,
    the measurement is noisy and nothing is dropped (all False).
    """
    x = np.asarray(x, dtype=float)
    none = np.zeros(len(x), dtype=bool)
    finite = np.isfinite(x)
    if finite.sum() < th.outlier_window_frames:
        return none
    filled = np.where(finite, x, np.median(x[finite]))
    rng = float(np.percentile(x[finite], 95) - np.percentile(x[finite], 5))
    if not rng > 0:
        return none
    med = ndimage.median_filter(filled, size=th.outlier_window_frames, mode="nearest")
    mask = np.abs(filled - med) > th.outlier_range_frac * rng
    if th.outlier_dilate_frames > 0:
        mask = ndimage.binary_dilation(mask, iterations=th.outlier_dilate_frames)
    if mask.mean() > th.outlier_max_share:
        return none
    return mask


def _p(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def _nrmse(x, e_cal, span) -> float:
    if span <= 0 or len(x) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((x - e_cal) ** 2)) / span)


def _apply_cal(mode: str, scale: str, p: dict, e: np.ndarray) -> np.ndarray:
    if mode == "none":
        return e
    if mode == "scale":
        return e + p["offset_log2"] if scale == "log" else p["gain"] * e
    return p["offset"] + p["gain"] * e


def _value_lags(ch, mode, data, mapping, t, x, th: Thresholds, step: float):
    """Delays from the values themselves (calibration "none": pitch, tempo).

    Returns global delay, per-segment delays, per-segment RMS residuals and the output span.
    """
    tm = mapping.time

    def efun(tt):
        return _domain(ch, expected_at(ch, data, mapping, tt))

    tau, _, _ = _best_lag(t, x, efun, tm.audio_start_s, tm.audio_end_s, th, step)
    lo, hi = ch.output_range
    span = abs(_domain(ch, np.array([hi]))[0] - _domain(ch, np.array([lo]))[0])
    edges = np.linspace(tm.audio_start_s, tm.audio_end_s, th.lag_segments + 1)
    seg_lags, seg_rmse = [], []
    for lo_t, hi_t in zip(edges[:-1], edges[1:], strict=True):
        lg, rm, _ = _best_lag(t, x, efun, lo_t, hi_t, th, step)
        seg_lags.append(lg)
        seg_rmse.append(rm)
    return tau, seg_lags, seg_rmse, float(span)


def _detail_lags(ch, data, mapping, t, x, th: Thresholds, step: float):
    """Delays from the month-to-month detail (loudness, brightness).

    With a free gain or offset, a delay of the slow trend cannot be told from the unknown response
    of the measurement (a delayed accelerating trend looks like a stronger one). The seasonal
    detail can: remove the 12-month mean from measurement and expected value and find the shift
    that maximises their correlation. The seasonal cycle lasts about 0.85 s at the declared time
    map, so delays beyond half of that alias and are NOT detectable this way.

    Returns (global delay, per-segment delays, peak correlation, correlation at zero delay).
    """
    tm = mapping.time
    grid = np.arange(tm.audio_start_s, tm.audio_end_s, step)
    xs = np.interp(grid, t, x)
    n_search = int(round(th.detail_lag_search_s / step))
    ext = np.arange(
        tm.audio_start_s - (n_search + 2) * step, tm.audio_end_s + (n_search + 2) * step, step
    )
    es = _domain(ch, expected_at(ch, data, mapping, ext))
    months_s = 12 * (tm.audio_end_s - tm.audio_start_s) / (len(data) - 1)
    w = max(3, int(round(months_s / step)))

    def detail(a):
        pad = np.pad(a, w, mode="edge")
        ma = np.convolve(pad, np.ones(w) / w, mode="same")[w:-w]
        return a - ma

    xd, ed = detail(xs), detail(es)
    off = int(round((tm.audio_start_s - ext[0]) / step))

    def corr_at(k, sl):
        # sound late by k frames: x(t) ~ e(t - k*step)
        a = xd[sl]
        idx = np.arange(len(xd))[sl] + off - k
        b = ed[idx]
        return pearson(a, b)

    def best(sl):
        ks = list(range(-n_search, n_search + 1))
        cs = [corr_at(k, sl) for k in ks]
        cs = [c if np.isfinite(c) else -1.0 for c in cs]
        i = int(np.argmax(cs))
        # parabolic refinement
        frac = 0.0
        if 0 < i < len(cs) - 1:
            y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
            den = y0 - 2 * y1 + y2
            if den != 0:
                frac = 0.5 * (y0 - y2) / den
        return (ks[i] + frac) * step, cs[i], cs[ks.index(0)]

    full = slice(0, len(xd))
    lag, peak, zero = best(full)
    n = len(xd)
    seg = []
    for i in range(th.lag_segments):
        sl = slice(i * n // th.lag_segments, (i + 1) * n // th.lag_segments)
        seg.append(best(sl)[0])
    return lag, seg, peak, zero


def _trimmed_range(values: list[float]) -> float:
    """Max minus min of the per-segment delays after dropping the one farthest from the median,
    so a single unreliable segment (for example one that holds a clamped value) does not
    decide a drift verdict."""
    v = np.asarray([a for a in values if np.isfinite(a)], dtype=float)
    if v.size == 0:
        return float("nan")
    if v.size > 3:
        v = np.delete(v, int(np.argmax(np.abs(v - np.median(v)))))
    return float(v.max() - v.min())


def _best_lag(t, x, efun, lo_t, hi_t, th: Thresholds, step: float):
    """Delay tau (s, positive = sound late) minimising the RMS residual in [lo_t, hi_t].

    Returns (tau, rmse at tau, rmse at tau = 0).
    """
    sel = (t >= lo_t) & (t <= hi_t)
    if sel.sum() < th.min_window_points:
        return float("nan"), float("nan"), float("nan")
    ts, xs = t[sel], x[sel]
    best = (np.inf, 0.0)
    zero = float(np.sqrt(np.mean((xs - efun(ts)) ** 2)))
    for tau in np.arange(-th.lag_search_s, th.lag_search_s + 1e-9, step):
        e = efun(ts - tau)
        if not np.all(np.isfinite(e)):
            continue
        rmse = float(np.sqrt(np.mean((xs - e) ** 2)))
        if rmse < best[0]:
            best = (rmse, float(tau))
    return best[1], best[0], zero


def _monthly(t, x, mapping, n, resolution_s=0.0):
    """Median measurement per data month (NaN where no valid frame). When one value spans more than
    a month (FM windows), the value at each month is interpolated between neighbouring values."""
    ts = mapping.time.sample_times(n)
    half = (ts[1] - ts[0]) / 2
    order = np.argsort(t)
    t, x = t[order], x[order]
    if resolution_s > 2 * half:
        inside = (ts >= t[0]) & (ts <= t[-1])
        return np.where(inside, np.interp(ts, t, x), np.nan)
    out = np.full(n, np.nan)
    lo = np.searchsorted(t, ts - half, side="left")
    hi = np.searchsorted(t, ts + half, side="left")
    for i in range(n):
        seg = x[lo[i] : hi[i]]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = np.median(seg)
    return out


def _moving_mean_12(a: np.ndarray) -> np.ndarray:
    """Centred 12-month mean (2x12 filter); NaN within 6 months of the ends."""
    k = np.ones(13)
    k[0] = k[-1] = 0.5
    k /= 12.0
    out = np.full(len(a), np.nan)
    if len(a) > 13:
        out[6:-6] = np.convolve(a, k, mode="valid")
    return out


def _trend_and_detail(ch, mapping, data, t, x_dom, resolution_s=0.0):
    """Yearly-trend agreement and month-to-month detail correlation."""
    n = len(data)
    m = _monthly(t, x_dom, mapping, n, resolution_s)
    e_m = _domain(ch, ch.to_output(data))
    tx, te = _moving_mean_12(m), _moving_mean_12(e_m)
    ok = np.isfinite(tx)
    idx = np.where(ok)[0]
    steps_x = tx[idx[12:]] - tx[idx[:-12]] if len(idx) > 12 else np.array([])
    steps_e = te[idx[12:]] - te[idx[:-12]] if len(idx) > 12 else np.array([])
    if steps_x.size == 0:
        mono = float("nan")
    else:
        exp_sign = np.sign(steps_e)
        good = exp_sign != 0
        mono = (
            float(np.mean(np.sign(steps_x[good]) == exp_sign[good])) if good.any() else float("nan")
        )
    dm = m - tx
    de = e_m - te
    both = np.isfinite(dm) & np.isfinite(de)
    detail = pearson(dm[both], de[both]) if both.sum() > 24 else float("nan")
    return mono, detail


def _windows(ch, mode, data, mapping, t, x, e_cal, span, th: Thresholds):
    out: list[DriftWindow] = []
    ts = mapping.time
    start = ts.audio_start_s
    while start + th.window_s <= ts.audio_end_s + 1e-9:
        end = start + th.window_s
        sel = (t >= start) & (t < end) & np.isfinite(x)
        if sel.sum() >= th.min_window_points:
            r = x[sel] - e_cal[sel]
            nr = float(np.sqrt(np.mean(r**2)) / span) if span > 0 else float("nan")
            spread_x = _p(x[sel], 95) - _p(x[sel], 5)
            spread_e = _p(e_cal[sel], 95) - _p(e_cal[sel], 5)
            stuck = bool(spread_e > 0.02 * span and spread_x < th.stuck_ratio * spread_e)
            if nr > th.drift_nrmse:
                d0 = _audio_to_data_time(mapping, len(data), start)
                d1 = _audio_to_data_time(mapping, len(data), end)
                out.append(
                    DriftWindow(
                        audio_start_s=float(start),
                        audio_end_s=float(end),
                        data_start=d0,
                        data_end=d1,
                        nrmse=nr,
                        stuck=stuck,
                        expected_mean=float(np.mean(e_cal[sel])),
                        measured_mean=float(np.mean(x[sel])),
                    )
                )
        start += th.window_hop_s
    return out


def _audio_to_data_time(mapping: Mapping, n: int, t: float) -> float:
    """Sample index (fractional) that sounds at audio time t; returned as 'month index'."""
    ts = mapping.time
    frac = (t - ts.audio_start_s) / (ts.audio_end_s - ts.audio_start_s)
    return float(np.clip(frac, 0, 1) * (n - 1))


def _merge_stuck_duration(windows: list[DriftWindow]) -> float:
    """Length (s) of the longest run of overlapping stuck windows."""
    stuck = sorted((w for w in windows if w.stuck), key=lambda w: w.audio_start_s)
    best = 0.0
    run_start = run_end = None
    for w in stuck:
        if run_end is not None and w.audio_start_s <= run_end + 1e-9:
            run_end = max(run_end, w.audio_end_s)
        else:
            run_start, run_end = w.audio_start_s, w.audio_end_s
        best = max(best, run_end - run_start)
    return best


REASON_TEXT = {
    "LOW_COVERAGE": "The declared dimension could not be measured, or too little of the record could be evaluated.",
    "NO_VARIATION": "The declared dimension barely changes, so it does not follow the data.",
    "REVERSED": "The dimension moves opposite to the declared polarity.",
    "SATURATION": "The dimension stops following the data and stays flat while the data keeps moving.",
    "SCALE_MISMATCH": "The shape is monotone but matches the other scale (log vs linear), not the declared one.",
    "TIME_OFFSET": "The sound follows the data but is shifted in time against the declared time map.",
    "TIME_DRIFT": "The sound follows the data but its delay changes along the record (wrong speed).",
    "WEAK_TRACKING": "Rank or linear correlation with the data is below the threshold.",
    "LARGE_ERROR": "The measured values differ from the declared values by more than the tolerance.",
    "DETAIL_LOST": "The trend is followed but month-to-month detail (seasonal cycle) is not.",
    "NOT_MONOTONE": "The long-term trend does not go the expected way year after year.",
}
PRIORITY = list(REASON_TEXT)


def score_channel(
    ch: Channel,
    mapping: Mapping,
    data: np.ndarray,
    series: Series,
    th: Thresholds = DEFAULT,
    frame_step_s: float = 512 / 22050,
) -> ChannelReport:
    mode = CALIBRATION[ch.dimension]
    tm = mapping.time
    if ch.dimension in ("fm_depth", "fm_carrier") and series.t.size > 1:
        frame_step_s = float(np.median(np.diff(series.t)))  # windows, not 23 ms frames
    in_span = (series.t >= tm.audio_start_s) & (series.t <= tm.audio_end_s)
    # coverage: for frame-based dims, share of frames in span that are valid; for tempo, the
    # share of the span covered by onsets (first to last onset).
    if ch.dimension == "tempo":
        valid_t = series.t[in_span & np.isfinite(series.x)]
        coverage = (
            float((valid_t.max() - valid_t.min()) / (tm.audio_end_s - tm.audio_start_s))
            if valid_t.size > 1
            else 0.0
        )
    else:
        coverage = float(np.mean(np.isfinite(series.x[in_span]))) if in_span.any() else 0.0
    sel = in_span & np.isfinite(series.x)
    t, x_raw = series.t[sel], series.x[sel]
    x = _domain(ch, x_raw)
    keep = np.isfinite(x)
    t, x, x_raw = t[keep], x[keep], x_raw[keep]
    checks: list[Check] = []
    failures: list[str] = []

    def fail(code: str):
        if code not in failures:
            failures.append(code)

    checks.append(Check("coverage", coverage, f">= {th.coverage_min}", coverage >= th.coverage_min))
    if coverage < th.coverage_min or len(t) < 24:
        fail("LOW_COVERAGE")
        return _finish(ch, mode, failures, checks, {}, float("nan"), [], [], coverage, len(t))

    if mode != "none":
        drop = drop_isolated_outliers(x, th)
        t, x, x_raw = t[~drop], x[~drop], x_raw[~drop]
        checks.append(
            Check(
                "outlier_frames_dropped",
                float(drop.sum()),
                f"<= {th.outlier_max_share:.0%} of frames",
                True,
                "isolated clicks removed before scoring; more than that is kept and scored as "
                "measured",
            )
        )

    e_nat = expected_at(ch, data, mapping, t)
    e = _domain(ch, e_nat)
    cal, params = calibrate(mode, ch.scale, x, e)
    span = _calibrated_span(ch, mode, params)
    nrmse = _nrmse(x, cal, span)
    nrmse_max = th.nrmse_affine_max if mode == "affine" else th.nrmse_max
    d_t = data_at(data, mapping, t)
    rho = spearman(x_raw, d_t) * ch.polarity_sign
    r = pearson(x, e)

    # Does the dimension respond at all?
    if mode == "none":
        spread_x = _p(x, 95) - _p(x, 5)
        spread_e = _p(e, 95) - _p(e, 5)
        response = spread_x / spread_e if spread_e > 0 else float("nan")
        checks.append(
            Check(
                "response",
                response,
                f">= {th.response_min}",
                bool(response >= th.response_min),
                "measured spread (p95-p5) / expected spread",
            )
        )
        responds = bool(response >= th.response_min)
    else:
        if ch.scale == "log":
            rel = _p(x, 95) - _p(x, 5)
            need = float(np.log2(1 + th.relative_variation_min))
        else:
            med = abs(float(np.median(x)))
            rel = (_p(x, 95) - _p(x, 5)) / med if med > 0 else 0.0
            need = th.relative_variation_min
        checks.append(
            Check(
                "relative_variation",
                float(rel),
                f">= {need:.3f}",
                bool(rel >= need),
                "spread (p95-p5) relative to the median level",
            )
        )
        responds = bool(rel >= need)
    if not responds:
        fail("NO_VARIATION")

    checks.append(
        Check(
            "spearman_signed",
            rho,
            f">= {th.spearman_min}",
            bool(rho >= th.spearman_min),
            "rank correlation of measurement with data, sign = declared polarity",
        )
    )
    checks.append(
        Check(
            "pearson_signed",
            r * 1.0,
            f">= {th.pearson_min}",
            bool(r >= th.pearson_min),
            "linear correlation of measurement with expected value, in the declared domain",
        )
    )
    checks.append(
        Check("nrmse", nrmse, f"<= {nrmse_max}", bool(nrmse <= nrmse_max), f"calibration: {mode}")
    )
    if responds and np.isfinite(rho) and rho <= -0.5:
        fail("REVERSED")

    # Time alignment
    step = frame_step_s
    drift_tol = th.lag_drift_tol_s
    if mode == "none":
        lag, seg_lags, seg_rmse, lag_span = _value_lags(ch, mode, data, mapping, t, x, th, step)
        finite = [v for v in seg_lags if np.isfinite(v)]
        at_edge = any(abs(abs(v) - th.lag_search_s) < 2 * step for v in [lag, *finite])
        seg_rel = float(np.sqrt(np.mean(np.square(seg_rmse))) / lag_span) if finite else np.nan
        time_explains = bool(
            np.isfinite(seg_rel) and seg_rel <= nrmse_max and nrmse >= th.time_gain * seg_rel
        )
        align_note = "from the values; the declared mapping fixes the absolute alignment"
        usable = True
    else:
        lag, seg_lags, peak, zero = _detail_lags(ch, data, mapping, t, x, th, step)
        finite = [v for v in seg_lags if np.isfinite(v)]
        at_edge = False
        time_explains = bool(peak >= th.detail_corr_min and (peak - zero) >= th.detail_lag_gain)
        drift_tol = th.detail_lag_drift_tol_s
        align_note = (
            "from the seasonal detail only; delays beyond +-"
            f"{th.detail_lag_search_s} s (half a seasonal cycle) cannot be detected for this "
            "dimension, because its response to the data is not known in absolute terms"
        )
        usable = bool(peak >= th.detail_corr_min)
        if not usable:
            align_note = "not evaluated: the seasonal detail does not correlate with the data"
    lag_range = _trimmed_range(finite)
    lag_tol = th.lag_tol_tempo_s if ch.dimension == "tempo" else th.lag_tol_s
    lag_valid = bool(responds and np.isfinite(rho) and rho > -0.5 and not at_edge and usable)
    if lag_valid:
        checks.append(
            Check(
                "lag_s",
                lag,
                f"|lag| <= {lag_tol}",
                bool(abs(lag) <= lag_tol),
                "best constant delay (positive = sound late); " + align_note,
            )
        )
        checks.append(
            Check(
                "lag_range_s",
                lag_range,
                f"<= {drift_tol}",
                bool(lag_range <= drift_tol),
                "spread of the best delay over 5 segments of the record",
            )
        )
    else:
        why = (
            "the best delay sits at the edge of the search range"
            if at_edge
            else align_note
            if not usable
            else "the dimension does not respond or runs the wrong way"
        )
        checks.append(Check("lag_s", None, f"|lag| <= {lag_tol}", None, "not evaluated: " + why))
        checks.append(Check("lag_range_s", None, f"<= {drift_tol}", None, "not evaluated: " + why))
        lag, lag_range = float("nan"), float("nan")

    # Drift windows and saturation
    windows = _windows(ch, mode, data, mapping, t, x, cal, span, th)
    stuck_len = _merge_stuck_duration(windows)
    checks.append(
        Check(
            "stuck_stretch_s",
            stuck_len,
            f"< {th.stuck_min_s}",
            bool(stuck_len < th.stuck_min_s),
            "longest stretch where the measurement is flat while the data moves",
        )
    )
    if responds and stuck_len >= th.stuck_min_s:
        fail("SATURATION")

    nrmse_ok = bool(nrmse <= nrmse_max)

    # Scale hypothesis check: score the same measurement against the other scale
    alt_nrmse = float("nan")
    if responds and not nrmse_ok:
        alt_scale = "linear" if ch.scale == "log" else "log"
        alt = Channel(
            ch.id,
            ch.dimension,
            ch.audio_param,
            ch.data_range,
            ch.output_range,
            ch.unit,
            alt_scale,
            ch.polarity,
        )
        x_alt = _domain(alt, x_raw)
        e_alt = _domain(alt, expected_at(alt, data, mapping, t))
        if np.all(np.isfinite(x_alt)) and np.all(np.isfinite(e_alt)):
            cal_alt, p_alt = calibrate(mode, alt_scale, x_alt, e_alt)
            alt_nrmse = _nrmse(x_alt, cal_alt, _calibrated_span(alt, mode, p_alt))
        checks.append(
            Check(
                "alt_scale_nrmse",
                alt_nrmse,
                f"<= {nrmse_max} and < 0.5 * nrmse to blame the scale",
                bool(np.isfinite(alt_nrmse) and alt_nrmse <= nrmse_max and alt_nrmse < 0.5 * nrmse),
                f"same measurement scored against a {alt_scale} mapping",
            )
        )
        if (
            np.isfinite(alt_nrmse)
            and alt_nrmse <= nrmse_max
            and alt_nrmse < 0.5 * nrmse
            and rho >= th.spearman_min
        ):
            fail("SCALE_MISMATCH")

    # A delay (five free per-segment delays) can also absorb a log/linear mix-up, so time is only
    # blamed when the other scale does not already explain the error without any delay.
    off = bool(np.isfinite(lag) and abs(lag) > lag_tol)
    drifting = bool(np.isfinite(lag_range) and lag_range > drift_tol)
    # time_explains separates time faults from other causes; when nothing else is wrong, a
    # failed delay check is itself the finding.
    if (
        lag_valid
        and (off or drifting)
        and "SCALE_MISMATCH" not in failures
        and (time_explains or not failures)
    ):
        fail("TIME_DRIFT" if drifting else "TIME_OFFSET")

    explained = ("REVERSED", "SATURATION", "TIME_OFFSET", "TIME_DRIFT", "SCALE_MISMATCH")
    weak = not (rho >= th.spearman_min) or not (r >= th.pearson_min)
    if responds and weak and not any(c in failures for c in explained):
        fail("WEAK_TRACKING")
    if not nrmse_ok and not failures:
        fail("LARGE_ERROR")

    # Trend monotonicity and month-to-month detail (only where the dimension resolves months)
    if MONTHLY_RESOLUTION[ch.dimension]:
        mono, detail = _trend_and_detail(ch, mapping, data, t, x, series.resolution_s)
        # A value that spans more than half a seasonal cycle cannot show the month-to-month detail.
        month_s = (tm.audio_end_s - tm.audio_start_s) / (len(data) - 1)
        detail_resolvable = series.resolution_s <= 6 * month_s
        checks.append(
            Check(
                "trend_agreement",
                mono,
                f">= {th.monotone_min}",
                bool(np.isfinite(mono) and mono >= th.monotone_min),
                "share of 12-month steps of the trend that go the expected way",
            )
        )
        if detail_resolvable:
            checks.append(
                Check(
                    "detail_corr",
                    detail,
                    f">= {th.detail_corr_min}",
                    bool(np.isfinite(detail) and detail >= th.detail_corr_min),
                    "correlation of month-to-month detail with the data's detail",
                )
            )
        else:
            detail = float("nan")
            checks.append(
                Check(
                    "detail_corr",
                    None,
                    f">= {th.detail_corr_min}",
                    None,
                    f"not evaluated: one measured value spans {series.resolution_s:.2f} s, "
                    f"{series.resolution_s / month_s:.0f} data months, more than half a seasonal cycle",
                )
            )
        if responds and "REVERSED" not in failures:
            if not np.isfinite(mono) and not failures:
                fail("LOW_COVERAGE")  # the trend could not be measured: not a verdict on the page
            if np.isfinite(mono) and mono < th.monotone_min and not failures:
                fail("NOT_MONOTONE")
            if (
                detail_resolvable
                and not (np.isfinite(detail) and detail >= th.detail_corr_min)
                and not failures
            ):
                fail("DETAIL_LOST")
    else:
        checks.append(
            Check(
                "trend_agreement",
                None,
                "n/a",
                None,
                "not computed: tempo has fewer than one event per data month",
            )
        )
        checks.append(
            Check(
                "detail_corr",
                None,
                "n/a",
                None,
                "not computed: tempo has fewer than one event per data month",
            )
        )

    params = dict(params)
    params["nrmse_span"] = span
    return _finish(ch, mode, failures, checks, params, lag, seg_lags, windows, coverage, len(t))


def _finish(ch, mode, failures, checks, params, lag, seg_lags, windows, coverage, n):
    ordered = [c for c in PRIORITY if c in failures]
    confounded = [
        c for c in ("NO_VARIATION", "REVERSED", "SATURATION", "SCALE_MISMATCH") if c in ordered
    ]
    if confounded and np.isfinite(lag):
        # a delay fitted to a curve with another fault is not a delay: do not report it
        lag = float("nan")
        for c in checks:
            if c.name in ("lag_s", "lag_range_s"):
                c.value, c.passed = None, None
                c.note = f"not evaluated: the {confounded[0]} fault confounds the delay estimate"
    primary = ordered[0] if ordered else None
    text = (
        REASON_TEXT[primary] if primary else "Follows the declared mapping within the thresholds."
    )
    return ChannelReport(
        channel_id=ch.id,
        dimension=ch.dimension,
        unit=ch.unit,
        scale=ch.scale,
        polarity=ch.polarity,
        calibration=mode,
        passed=not ordered,
        primary_reason=primary,
        failures=ordered,
        reason_text=text,
        checks=checks,
        calibration_params=params,
        lag_s=float(lag),
        segment_lags_s=[float(v) for v in seg_lags],
        drift_windows=windows,
        coverage=float(coverage),
        n_points=int(n),
    )
