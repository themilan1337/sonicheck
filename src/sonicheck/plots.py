"""Figures: spectrogram of the sound, the measured dimension against the declared curve, residual.

One figure per checked channel. Top: spectrogram with the declared curve overlaid when the
dimension is pitch (this is the visual comparison Chafe suggests). Middle: the measurement and
the calibrated declared value over audio time, flagged drift windows shaded. Bottom: residual
as a share of the output range with the drift threshold.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .extract import ANALYSIS_SR, Series  # noqa: E402
from .mapping import Channel, Mapping  # noqa: E402
from .score import ChannelReport, _domain, expected_at  # noqa: E402


def calibrated_expected(
    ch: Channel, mapping: Mapping, data: np.ndarray, rep: ChannelReport, t: np.ndarray
) -> np.ndarray:
    """Declared value at audio times t, after the calibration found by the scorer, in natural units."""
    e = _domain(ch, expected_at(ch, data, mapping, t))
    p = rep.calibration_params
    if rep.calibration == "scale":
        e = e + p["offset_log2"] if ch.scale == "log" else p["gain"] * e
    elif rep.calibration == "affine":
        e = p["offset"] + p["gain"] * e
    return 2.0**e if ch.scale == "log" else e


def plot_channel(
    path: str | Path,
    y: np.ndarray,
    series: Series,
    ch: Channel,
    mapping: Mapping,
    data: np.ndarray,
    rep: ChannelReport,
    title: str,
) -> None:
    tm = mapping.time
    fig, ax = plt.subplots(
        3, 1, figsize=(10, 8.2), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.6]}
    )
    spec = np.abs(librosa.stft(y, n_fft=4096, hop_length=512))
    db = librosa.amplitude_to_db(spec, ref=np.max, top_db=70)
    times = librosa.frames_to_time(np.arange(spec.shape[1]), sr=ANALYSIS_SR, hop_length=512)
    freqs = librosa.fft_frequencies(sr=ANALYSIS_SR, n_fft=4096)
    ax[0].pcolormesh(times, freqs[1:], db[1:], shading="auto", cmap="magma", rasterized=True)
    tt = np.linspace(0, tm.duration_s, 1200)
    if ch.dimension == "pitch":
        ax[0].set_yscale("log")
        ax[0].set_ylim(100, 2000)
        ax[0].plot(
            tt,
            expected_at(ch, data, mapping, tt),
            color="cyan",
            lw=1.0,
            ls="--",
            label="declared pitch (from the mapping block and the data)",
        )
        ax[0].legend(loc="upper left", fontsize=8)
    else:
        ax[0].set_ylim(0, 4000)
    ax[0].set_ylabel("frequency (Hz)")
    ax[0].set_title(f"{title}\nspectrogram of the rendered sound")

    ok = np.isfinite(series.x) & (series.t >= tm.audio_start_s) & (series.t <= tm.audio_end_s)
    e_plot = calibrated_expected(ch, mapping, data, rep, series.t[ok])
    ax[1].plot(series.t[ok], e_plot, color="tab:blue", lw=1.6, label="declared value (calibrated)")
    ax[1].plot(
        series.t[ok], series.x[ok], ".", color="tab:red", ms=2.5, label=f"measured ({series.name})"
    )
    if ch.scale == "log":
        ax[1].set_yscale("log")
    ax[1].set_ylabel(f"{ch.dimension} ({series.unit})")
    ax[1].legend(loc="upper left", fontsize=8)
    for w in rep.drift_windows:
        ax[1].axvspan(w.audio_start_s, w.audio_end_s, color="red", alpha=0.10, lw=0)

    span = rep.calibration_params.get("nrmse_span", 1.0) or 1.0
    xm = _domain(ch, series.x[ok])
    em = _domain(ch, e_plot)
    ax[2].plot(series.t[ok], (xm - em) / span * 100, color="black", lw=0.7)
    from .score import DEFAULT

    lim = DEFAULT.drift_nrmse * 100
    ax[2].axhline(lim, color="red", lw=0.8, ls=":")
    ax[2].axhline(-lim, color="red", lw=0.8, ls=":")
    ax[2].set_ylabel("residual (% of range)")
    ax[2].set_xlabel(
        "audio time (s)   [data time runs 1958 to 2026 across the declared audio span]"
    )
    ax[2].set_xlim(0, tm.duration_s)
    verdict = "PASS" if rep.passed else f"FAIL: {rep.primary_reason}"
    delay = f"{rep.lag_s:+.2f} s" if np.isfinite(rep.lag_s) else "not evaluated"
    ax[1].set_title(
        f"{verdict}   rank corr {_val(rep, 'spearman_signed')}, "
        f"nrmse {_val(rep, 'nrmse')}, delay {delay}   (red bands: flagged drift windows)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _val(rep: ChannelReport, name: str) -> str:
    for c in rep.checks:
        if c.name == name and c.value is not None and np.isfinite(c.value):
            return f"{c.value:.3f}"
    return "n/a"
