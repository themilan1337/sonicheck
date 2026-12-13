"""Extract one sound dimension at a time from a rendered signal.

Each extractor returns a `Series`: times in seconds and the measured value, NaN where the
measurement is not valid (silence, unvoiced). Only the dimension the page declares is ever
used for the verdict; `diagnose` runs all extractors to explain a failure.

Dimension -> measurement
  pitch       fundamental frequency in Hz, pYIN (Mauch and Dixon 2014) through librosa.pyin
  loudness    RMS amplitude per frame (linear). For one sine of peak gain g it equals g / sqrt(2);
              the scorer calibrates the factor instead of assuming a waveform.
  brightness  spectral centroid in Hz, a proxy for FM modulation index or filter cutoff
  fm_carrier  carrier frequency of an FM tone in Hz: the spectral centroid over a window of at least
              two modulation periods (the first moment of an FM spectrum is the carrier while no
              sideband folds below 0 Hz). pYIN loses a carrier that a wide vibrato smears.
  fm_depth    peak frequency deviation of an FM tone in Hz. With the carrier and modulator frequency
              declared: the deviation whose synthetic FM spectrum best matches the measured window
              (analysis by synthesis; exact also when sidebands fold below 0 Hz). Without them:
              sqrt(2) times the spectral standard deviation (exact while the sidebands stay above
              0 Hz). The spectral centroid is NOT a measure of FM depth (README, "FM depth").
  tempo       onset rate in events per second: 1 / inter-onset interval, placed at the onset
              that starts the interval (librosa onset detection)

Analysis sample rate is 22050 Hz; frames are 2048 samples with hop 512 (23.2 ms) except
tempo, which uses hop 128 for onset timing.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

ANALYSIS_SR = 22050
FRAME = 2048
HOP = 512
ONSET_HOP = 128
PEAK_FRAME = 1024
SILENCE_RMS = 3e-3  # about -50 dBFS; frames below this carry no pitch or brightness


@dataclass(frozen=True)
class Series:
    t: np.ndarray
    x: np.ndarray
    name: str = ""
    unit: str = ""
    resolution_s: float = 0.0  # time span of one value, when longer than one frame (FM windows)

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.x)


def to_analysis_rate(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if sr == ANALYSIS_SR:
        return y
    return librosa.resample(y, orig_sr=sr, target_sr=ANALYSIS_SR)


def _frame_times(n: int, hop: int = HOP) -> np.ndarray:
    return librosa.frames_to_time(np.arange(n), sr=ANALYSIS_SR, hop_length=hop)


def _rms(y: np.ndarray) -> np.ndarray:
    return librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]


def extract_pitch(y: np.ndarray, fmin: float = 55.0, fmax: float = 2093.0) -> Series:
    """pYIN f0 in Hz; NaN for unvoiced or near-silent frames. `y` is at ANALYSIS_SR."""
    f0, voiced, _ = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=ANALYSIS_SR, frame_length=FRAME, hop_length=HOP
    )
    rms = _rms(y)
    n = min(len(f0), len(rms))
    f0 = f0[:n].copy()
    f0[~voiced[:n] | (rms[:n] < SILENCE_RMS)] = np.nan
    return Series(_frame_times(n), f0, "pitch", "Hz")


def extract_loudness(y: np.ndarray) -> Series:
    rms = _rms(y)
    return Series(_frame_times(len(rms)), rms.astype(float), "loudness", "RMS amplitude")


def extract_loudness_peak(y: np.ndarray, frame: int = PEAK_FRAME) -> Series:
    """Peak absolute amplitude per frame, the amplitude the page's gain sets.

    For one carrier of gain g it equals g whatever the FM index; the RMS does not (README, "Loudness
    and FM"). It is the amplitude envelope, not a loudness model. The frame (1024 samples, 46 ms)
    holds at least two periods down to 43 Hz; a longer frame reports the largest gain inside it and
    smears a gain that moves (2048 samples lost the month-to-month detail on one test page)."""
    padded = np.pad(np.asarray(y, dtype=np.float32), frame // 2)
    n = 1 + len(y) // HOP
    if len(padded) < frame:
        return Series(np.array([]), np.array([]), "loudness", "peak amplitude")
    peak = np.abs(librosa.util.frame(padded, frame_length=frame, hop_length=HOP)).max(axis=0)
    peak = peak[:n]
    return Series(_frame_times(len(peak)), peak.astype(float), "loudness", "peak amplitude")


def extract_brightness(y: np.ndarray) -> Series:
    cent = librosa.feature.spectral_centroid(y=y, sr=ANALYSIS_SR, n_fft=FRAME, hop_length=HOP)[0]
    rms = _rms(y)
    n = min(len(cent), len(rms))
    cent = cent[:n].astype(float).copy()
    cent[rms[:n] < SILENCE_RMS] = np.nan
    return Series(_frame_times(n), cent, "brightness", "spectral centroid, Hz")


FM_FIT_GRID = 96  # coarse log-spaced deviations tried per window, then a fine local grid
FM_FIT_FINE = 20


def _power_spectrum(seg: np.ndarray) -> np.ndarray:
    p = np.abs(np.fft.rfft(seg * np.hanning(seg.shape[-1]), axis=-1)) ** 2
    total = p.sum(axis=-1, keepdims=True)
    return p / np.where(total > 0, total, 1.0)


def fm_tone(
    carrier_hz: float, modulator_hz: float, deviation_hz, t: np.ndarray, phase: float = 0.0
) -> np.ndarray:
    """sin(2 pi fc t + phase - (dev / fm) cos(2 pi fm t)): what two Web Audio oscillators produce when
    the modulator (sine, phase 0) drives the carrier's frequency through a gain of `deviation_hz`.
    The oscillator integrates the frequency, so `phase` is the index at the start (dev / fm) plus
    whatever the changing depth added; it only matters when the carrier and modulator frequency are
    in a whole-number ratio, where the sidebands that fold below 0 Hz land on the others.
    `deviation_hz` may be an array; the result has one row per value."""
    dev = np.atleast_1d(np.asarray(deviation_hz, dtype=float))[:, None]
    arg = 2 * np.pi * carrier_hz * t[None, :] + phase
    return np.sin(arg - (dev / modulator_hz) * np.cos(2 * np.pi * modulator_hz * t[None, :]))


def fm_deviation_spread(seg: np.ndarray, sr: int = ANALYSIS_SR) -> float:
    """Peak FM deviation from the spectral standard deviation: sqrt(2) * sigma.

    The instantaneous frequency of an FM tone is fc + dev * sin(...), whose variance is dev^2 / 2,
    and the spectral variance of the tone equals it while no sideband folds below 0 Hz (fc well
    above dev). The window must span at least one modulation period."""
    p = _power_spectrum(np.asarray(seg, dtype=float))
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    m1 = float((f * p).sum())
    return float(np.sqrt(2 * max(float((f * f * p).sum()) - m1 * m1, 0.0)))


def _fm_fit(
    seg: np.ndarray, t0: float, carrier_hz: float, modulator_hz: float, phase: float, sr: int
) -> tuple[float, float]:
    """(deviation, squared spectral distance) of the best synthetic FM tone with this carrier phase."""
    seg = np.asarray(seg, dtype=float)
    t = t0 + np.arange(len(seg)) / sr
    target = np.sqrt(_power_spectrum(seg))

    def best(devs: np.ndarray) -> tuple[float, float]:
        cand = np.sqrt(_power_spectrum(fm_tone(carrier_hz, modulator_hz, devs, t, phase)))
        dist = ((cand - target) ** 2).sum(axis=-1)
        i = int(np.argmin(dist))
        return float(devs[i]), float(dist[i])

    top = max(0.45 * sr - carrier_hz, 10.0)  # sidebands up to Nyquist
    coarse = np.geomspace(0.5, top, FM_FIT_GRID)
    step = coarse[1] / coarse[0]
    c, _ = best(coarse)
    return best(np.linspace(c / step, c * step, FM_FIT_FINE))


def fm_deviation_fit(
    seg: np.ndarray,
    t0: float,
    carrier_hz: float,
    modulator_hz: float,
    sr: int = ANALYSIS_SR,
    phase: float = 0.0,
) -> float:
    """Peak FM deviation by analysis by synthesis: the deviation whose synthetic FM tone (both
    oscillators started at audio time 0, carrier phase `phase`) has the power spectrum closest to
    the window's.

    `t0` is the audio time of the window's first sample. Needs the declared carrier and modulator
    frequencies; in return it stays exact when the sidebands fold below 0 Hz (carrier equal to or
    below the deviation), where the spread is biased and the centroid is useless."""
    return _fm_fit(seg, t0, carrier_hz, modulator_hz, phase, sr)[0]


def fm_carrier_phase(
    y: np.ndarray, carrier_hz: float, modulator_hz: float, starts, n: int
) -> float:
    """The carrier phase offset (radians) that lets the FM spectrum match best, one value for the
    page: a page's oscillators start together, so the offset (the starting index plus a small
    drift) is a constant, found on up to 16 windows spread over the record that are not silent.
    It decides the answer only for whole-number carrier to modulator ratios."""
    loud = [i for i in starts if np.sqrt(np.mean(y[i : i + n] ** 2)) >= SILENCE_RMS]
    if not loud:
        return 0.0
    pick = [loud[k] for k in np.linspace(0, len(loud) - 1, min(16, len(loud))).astype(int)]

    def cost(phase: float) -> float:
        return sum(
            _fm_fit(y[i : i + n], i / ANALYSIS_SR, carrier_hz, modulator_hz, phase, ANALYSIS_SR)[1]
            for i in pick
        )

    coarse = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    c = float(coarse[int(np.argmin([cost(p) for p in coarse]))])
    fine = c + np.linspace(-np.pi / 12, np.pi / 12, 5)
    return float(fine[int(np.argmin([cost(p) for p in fine]))])


def _fm_windows(y: np.ndarray, modulator_hz: float | None, window_s: float | None, hop_s: float):
    """Window starts (samples), window length (samples) and centre times for the FM extractors.

    The default window is three modulation periods but at least 0.2 s (0.6 s when the modulator
    frequency is not declared, so 5 Hz and faster). Three, because with a Hann window the squared
    weight only has components at 0, 1 and 2 over the window length: a modulation of three periods
    or more cannot leak into the carrier or the spread, whatever its phase at the window start (with
    two periods the carrier estimate swung by plus and minus 30 Hz). The hop (0.05 s) is shorter than
    one data month at the usual time map (0.075 s), so every month has a value."""
    w = window_s or (max(0.2, 3 / modulator_hz) if modulator_hz else 0.6)
    n, hop = int(w * ANALYSIS_SR), int(hop_s * ANALYSIS_SR)
    starts = np.arange(0, len(y) - n + 1, hop) if len(y) >= n else np.array([], dtype=int)
    return starts, n, (starts + n / 2) / ANALYSIS_SR


def extract_fm_depth(
    y: np.ndarray,
    carrier_hz: float | None = None,
    modulator_hz: float | None = None,
    window_s: float | None = None,
    hop_s: float = 0.05,
) -> Series:
    """Peak FM deviation in Hz per window (NaN in near silence): the fit when both frequencies are
    declared, the spread otherwise."""
    starts, n, t = _fm_windows(y, modulator_hz, window_s, hop_s)
    x = np.full(len(starts), np.nan)
    phase = fm_carrier_phase(y, carrier_hz, modulator_hz, starts, n) if carrier_hz else 0.0
    for k, i in enumerate(starts):
        seg = y[i : i + n]
        if np.sqrt(np.mean(seg**2)) < SILENCE_RMS:
            continue
        if carrier_hz and modulator_hz:
            x[k] = fm_deviation_fit(seg, i / ANALYSIS_SR, carrier_hz, modulator_hz, phase=phase)
        else:
            x[k] = fm_deviation_spread(seg)
    return Series(t, x, "fm_depth", "FM peak deviation, Hz", n / ANALYSIS_SR)


def extract_fm_carrier(
    y: np.ndarray,
    modulator_hz: float | None = None,
    window_s: float | None = None,
    hop_s: float = 0.05,
) -> Series:
    """Carrier frequency of an FM tone in Hz per window (NaN in near silence): the spectral centroid."""
    starts, n, t = _fm_windows(y, modulator_hz, window_s, hop_s)
    f = np.fft.rfftfreq(n, 1 / ANALYSIS_SR)
    x = np.full(len(starts), np.nan)
    for k, i in enumerate(starts):
        seg = y[i : i + n]
        if np.sqrt(np.mean(seg**2)) >= SILENCE_RMS:
            x[k] = float((f * _power_spectrum(seg)).sum())
    return Series(t, x, "fm_carrier", "FM carrier, Hz", n / ANALYSIS_SR)


def detect_onsets(y: np.ndarray) -> np.ndarray:
    """Onset times in seconds."""
    env = librosa.onset.onset_strength(y=y, sr=ANALYSIS_SR, hop_length=ONSET_HOP)
    frames = librosa.onset.onset_detect(
        onset_envelope=env, sr=ANALYSIS_SR, hop_length=ONSET_HOP, units="frames"
    )
    return librosa.frames_to_time(frames, sr=ANALYSIS_SR, hop_length=ONSET_HOP)


def tempo_from_onsets(onsets: np.ndarray) -> Series:
    """Rate = 1 / inter-onset interval, placed at the onset that starts the interval."""
    onsets = np.asarray(onsets, dtype=float)
    if onsets.size < 2:
        return Series(np.array([]), np.array([]), "tempo", "events per second")
    ioi = np.diff(onsets)
    return Series(onsets[:-1], 1.0 / ioi, "tempo", "events per second")


def extract_tempo(y: np.ndarray) -> Series:
    return tempo_from_onsets(detect_onsets(y))


EXTRACTORS = {
    "pitch": extract_pitch,
    "loudness": extract_loudness,
    "brightness": extract_brightness,
    "tempo": extract_tempo,
    "fm_depth": extract_fm_depth,
    "fm_carrier": extract_fm_carrier,
}


def extract(dimension: str, y: np.ndarray) -> Series:
    """Extract exactly one dimension from audio at ANALYSIS_SR."""
    if dimension not in EXTRACTORS:
        raise ValueError(f"unknown dimension {dimension!r}")
    return EXTRACTORS[dimension](y)
