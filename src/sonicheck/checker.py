"""Check a rendered sonification page: score every declared channel, explain failures.

Only the declared dimension decides the verdict of a channel. When a channel fails because the
dimension does not respond or does not correlate, the other dimensions are measured too, purely
to tell the reader where the data went ("loudness follows the data"); they never change a verdict.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .data import DataSeries, load_noaa_csv
from .extract import (
    ANALYSIS_SR,
    Series,
    extract_fm_carrier,
    extract_fm_depth,
    extract_loudness_peak,
    extract_pitch,
    to_analysis_rate,
)
from .extract import extract as extract_dimension
from .mapping import Channel, Mapping, declared_param_name, static_automated_params
from .render import Rendering, render_page
from .score import (
    DEFAULT,
    ChannelReport,
    Thresholds,
    _domain,
    data_at,
    expected_at,
    score_channel,
    spearman,
)


@dataclass
class PageReport:
    page: str
    passed: bool
    channels: list[ChannelReport]
    code_warnings: list[str]
    code_notes: list[str]
    audio_sha256: str
    audio_peak: float
    sample_rate: int
    duration_s: float
    thresholds: dict
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return _clean(asdict(self))


def _clean(obj):
    """Replace NaN and infinity by None so the JSON is strict."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    return obj


def _smooth(series: Series, seconds: float) -> Series:
    """Rolling median over `seconds` (declared per channel, e.g. to look through a vibrato)."""
    if seconds <= 0 or series.t.size < 3:
        return series
    step = float(np.median(np.diff(series.t)))
    w = max(1, int(round(seconds / step)) | 1)
    x = series.x.copy()
    half = w // 2
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        seg = x[max(0, i - half) : i + half + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= max(1, w // 2) and np.isfinite(x[i]):
            out[i] = np.median(seg)
    return Series(series.t, out, series.name, series.unit, series.resolution_s)


def _extract_for(ch: Channel, y: np.ndarray) -> Series:
    return _smooth(_extract_raw(ch, y), ch.smooth_s)


def _extract_raw(ch: Channel, y: np.ndarray) -> Series:
    if ch.dimension == "pitch":
        lo, hi = ch.output_range
        fmin = float(np.clip(min(lo, hi) / 2, 40, 2000))
        fmax = float(np.clip(max(lo, hi) * 2, 200, 0.45 * ANALYSIS_SR))
        return extract_pitch(y, fmin=fmin, fmax=fmax)
    if ch.dimension == "fm_depth":
        return extract_fm_depth(y, ch.carrier_hz or None, ch.modulator_hz or None)
    if ch.dimension == "fm_carrier":
        return extract_fm_carrier(y, ch.modulator_hz or None)
    if ch.dimension == "loudness" and ch.measure == "peak":
        return extract_loudness_peak(y)
    return extract_dimension(ch.dimension, y)


def code_checks(mapping: Mapping, automation: list[dict], html: str | None = None) -> list[str]:
    """Compare what each channel claims with what the page asked Web Audio to do.

    Uses the automation calls recorded while the page ran (which AudioParam received how many
    distinct values) and, if the page source is given, a text search for automation calls.
    Heuristic: two GainNodes are not told apart. Warnings only; they never decide a verdict.
    """
    distinct: dict[str, set[float]] = defaultdict(set)
    for ev in automation:
        if ev.get("value") is not None:
            distinct[ev["param"]].add(round(float(ev["value"]), 6))
    times: dict[str, set[float]] = defaultdict(set)
    for ev in automation:
        if ev.get("time") is not None:
            times[ev["param"]].add(round(float(ev["time"]), 6))
    warns = []
    for ch in mapping.channels:
        p = ch.audio_param
        n = len(distinct.get(p, ()))
        if not p:
            warns.append(f"{ch.id}: mapping block names no audio_param")
        elif n == 0:
            others = ", ".join(f"{k} ({len(v)} values)" for k, v in sorted(distinct.items()))
            warns.append(
                f"{ch.id}: declared {p} but the page never automated it; it automated: "
                f"{others or 'nothing'}"
            )
        elif ch.dimension == "tempo":
            # tempo lives in the timing of the events (a click envelope), not in their values
            n_times = len(times.get(p, ()))
            if n_times < 20:
                warns.append(
                    f"{ch.id}: declared {p} is scheduled at only {n_times} distinct time(s)"
                )
        elif n < 5:
            warns.append(f"{ch.id}: declared {p} receives only {n} distinct value(s) from the page")
    if html is not None:
        found = static_automated_params(html)
        for ch in mapping.channels:
            name = declared_param_name(ch.audio_param)
            if ch.audio_param and name not in found:
                warns.append(
                    f"{ch.id}: source text has no automation call on '.{name}.' (text search)"
                )
    return warns


AUTOMATION_NRMSE_MAX = 0.005  # of the output range
AUTOMATION_RANK_MIN = 0.999


@dataclass
class AutomationNote:
    channel_id: str
    follows: bool
    text: str


def automation_fidelity(
    mapping: Mapping, data: np.ndarray, automation: list[dict]
) -> list[AutomationNote]:
    """Score the parameter values the page *scheduled* against the declared mapping (no audio).

    Only for pitch and loudness channels whose audio_param is declared by no other channel, that
    one node of the page automates (two GainNodes would be mixed up), with at least 20 timed
    events. A channel that names its node (`"node": "GainNode#2"`, counted in creation order)
    is checked on that node alone, for any dimension. This is a check of the code, not of the sound: it can show that a failed audio
    measurement is a measurement problem (for example pitch tracking through a wide vibrato)
    and not a wrong mapping.
    """
    notes = []
    tm = mapping.time
    for ch in mapping.channels:
        if ch.dimension not in ("pitch", "loudness") and not ch.node:
            continue
        if not ch.node and sum(c.audio_param == ch.audio_param for c in mapping.channels) != 1:
            continue
        by_node: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for e in automation:
            in_span = e.get("time") is not None and (
                tm.audio_start_s - 1e-6 <= e["time"] <= tm.audio_end_s + 1e-6
            )
            if (
                e["param"] == ch.audio_param
                and in_span
                and e.get("value")
                and (not ch.node or e.get("node") == ch.node)
            ):
                by_node[e.get("node", "")].append((e["time"], e["value"]))
        big = [v for v in by_node.values() if len(v) >= 20]
        if len(big) != 1:
            continue
        ev = sorted(big[0])
        t = np.array([a for a, _ in ev])
        v = np.array([b for _, b in ev], dtype=float)
        xd, ed = _domain(ch, v), _domain(ch, expected_at(ch, data, mapping, t))
        lo, hi = (_domain(ch, np.array([x]))[0] for x in ch.output_range)
        nrmse = float(np.sqrt(np.mean((xd - ed) ** 2)) / abs(hi - lo))
        rho = spearman(v, data_at(data, mapping, t)) * ch.polarity_sign
        # Scheduled values are exact numbers, so the bar is much tighter than for measured sound.
        follows = bool(nrmse <= AUTOMATION_NRMSE_MAX and rho >= AUTOMATION_RANK_MIN)
        rho_txt = f"{rho:+.3f}" if np.isfinite(rho) else "n/a"
        notes.append(
            AutomationNote(
                ch.id,
                follows,
                f"{ch.id}: the {ch.audio_param} values the page scheduled "
                f"{'follow' if follows else 'do NOT follow'} the declared mapping "
                f"(n={len(ev)} events, nrmse {nrmse:.3f}, rank corr {rho_txt}); "
                "this checks the code, not the sound",
            )
        )
    return notes


def diagnose(
    report: ChannelReport,
    y: np.ndarray,
    data: np.ndarray,
    mapping: Mapping,
    th: Thresholds,
    cache: dict[str, Series],
) -> list[str]:
    """Which other dimensions follow the data? Only run for channels that did not respond."""
    out = []
    tm = mapping.time
    for dim in ("pitch", "loudness", "brightness", "tempo"):
        if dim == report.dimension:
            continue
        if dim not in cache:
            if dim == "pitch":
                cache[dim] = extract_pitch(y, fmin=110.0, fmax=1760.0)
            else:
                cache[dim] = extract_dimension(dim, y)
        s = cache[dim]
        sel = (s.t >= tm.audio_start_s) & (s.t <= tm.audio_end_s) & np.isfinite(s.x)
        if sel.sum() < 24:
            continue
        x = s.x[sel]
        rho = spearman(x, data_at(data, mapping, s.t[sel]))
        med = abs(float(np.median(x)))
        spread = (np.percentile(x, 95) - np.percentile(x, 5)) / med if med > 0 else 0.0
        if np.isfinite(rho) and abs(rho) >= 0.9 and spread >= th.relative_variation_min:
            out.append(
                f"{dim} follows the data (rank correlation {rho:+.2f}, "
                f"spread {spread * 100:.0f} % of its median)"
            )
    return out


def check_rendering(
    rendering: Rendering,
    data: DataSeries,
    th: Thresholds = DEFAULT,
    page_name: str = "",
    html: str | None = None,
    series_out: dict[str, Series] | None = None,
) -> PageReport:
    """`series_out`, when given, receives each channel's measured series by channel id (the figures
    need them, and an FM-depth fit takes a while to compute twice)."""
    mapping = rendering.mapping
    y = to_analysis_rate(rendering.audio, rendering.sample_rate)
    reports = []
    cache: dict[str, Series] = {}
    notes = automation_fidelity(mapping, data.values, rendering.automation)
    follows = {n.channel_id: n.follows for n in notes}
    for ch in mapping.channels:
        series = _extract_for(ch, y)
        if series_out is not None:
            series_out[ch.id] = series
        cache.setdefault(ch.dimension, series)
        rep = score_channel(ch, mapping, data.values, series, th)
        if not rep.passed and rep.primary_reason in (
            "NO_VARIATION",
            "WEAK_TRACKING",
            "LOW_COVERAGE",
        ):
            rep.diagnosis = diagnose(rep, y, data.values, mapping, th, cache)
        if not rep.passed and follows.get(ch.id):
            rep.diagnosis.append(
                "the values the page scheduled for this parameter DO follow the declared mapping "
                "(code check), so this failure may come from measuring the sound, not from the page"
            )
        reports.append(rep)
    return PageReport(
        page=page_name,
        passed=all(r.passed for r in reports),
        channels=reports,
        code_warnings=code_checks(mapping, rendering.automation, html),
        code_notes=[n.text for n in notes],
        audio_sha256=rendering.sha256,
        audio_peak=rendering.peak,
        sample_rate=rendering.sample_rate,
        duration_s=len(rendering.audio) / rendering.sample_rate,
        thresholds=asdict(th),
    )


def check_page(
    page_path: str | Path, th: Thresholds = DEFAULT, mapping_path: str | Path | None = None
) -> tuple[PageReport, Rendering]:
    page_path = Path(page_path)
    html = page_path.read_text(encoding="utf-8")
    rendering = render_page(page_path, mapping_path)
    data = load_noaa_csv(column=rendering.mapping.dataset_column)
    report = check_rendering(rendering, data, th, page_name=page_path.stem, html=html)
    return report, rendering
