"""Extract one sound dimension at a time from a rendered signal.

Each extractor returns a `Series`: times in seconds and the measured value, NaN where the
measurement is not valid (silence, unvoiced). Only the dimension the page declares is ever
used for the verdict; `diagnose` runs all extractors to explain a failure.

Dimension -> measurement
  pitch       fundamental frequency in Hz, pYIN (Mauch and Dixon 2014) through librosa.pyin
  loudness    RMS amplitude per frame (linear). For one sine of peak gain g it equals g / sqrt(2);
              the scorer calibrates the factor instead of assuming a waveform.
  brightness  spectral centroid in Hz, a proxy for FM modulation index or filter cutoff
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
SILENCE_RMS = 3e-3  # about -50 dBFS; frames below this carry no pitch or brightness


@dataclass(frozen=True)
class Series:
    t: np.ndarray
    x: np.ndarray
    name: str = ""
    unit: str = ""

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


def extract_brightness(y: np.ndarray) -> Series:
    cent = librosa.feature.spectral_centroid(y=y, sr=ANALYSIS_SR, n_fft=FRAME, hop_length=HOP)[0]
    rms = _rms(y)
    n = min(len(cent), len(rms))
    cent = cent[:n].astype(float).copy()
    cent[rms[:n] < SILENCE_RMS] = np.nan
    return Series(_frame_times(n), cent, "brightness", "spectral centroid, Hz")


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
}


def extract(dimension: str, y: np.ndarray) -> Series:
    """Extract exactly one dimension from audio at ANALYSIS_SR."""
    if dimension not in EXTRACTORS:
        raise ValueError(f"unknown dimension {dimension!r}")
    return EXTRACTORS[dimension](y)
