"""Extraction tested on SYNTHETIC audio generated in the test (tones, clicks), not on pages."""

import numpy as np
import pytest

from sonicheck.extract import (
    ANALYSIS_SR,
    detect_onsets,
    extract_brightness,
    extract_loudness,
    extract_pitch,
    extract_tempo,
    tempo_from_onsets,
    to_analysis_rate,
)

SR = ANALYSIS_SR


def tone(freq_of_t, dur, amp=0.3):
    t = np.arange(int(dur * SR)) / SR
    f = freq_of_t(t)
    phase = 2 * np.pi * np.cumsum(f) / SR
    return t, (amp * np.sin(phase)).astype(np.float32)


def test_pitch_glide_is_tracked_within_20_cents():
    # synthetic exponential glide 220 -> 880 Hz over 4 s
    t, y = tone(lambda t: 220 * 4 ** (t / 4.0), 4.0)
    s = extract_pitch(y, fmin=110, fmax=1760)
    sel = (s.t > 0.2) & (s.t < 3.8) & s.valid
    assert sel.mean() > 0.5 * 1.0 or sel.sum() > 100
    truth = 220 * 4 ** (s.t[sel] / 4.0)
    cents = 1200 * np.log2(s.x[sel] / truth)
    assert np.median(np.abs(cents)) < 10
    assert np.percentile(np.abs(cents), 95) < 20


def test_constant_pitch_stays_constant():
    _, y = tone(lambda t: np.full_like(t, 440.0), 3.0)
    s = extract_pitch(y, fmin=110, fmax=1760)
    v = s.x[(s.t > 0.2) & (s.t < 2.8) & s.valid]
    assert np.ptp(1200 * np.log2(v / 440)) < 15  # cents


def test_silence_gives_no_pitch_and_no_brightness():
    y = np.zeros(SR * 2, dtype=np.float32)
    assert not extract_pitch(y, fmin=110, fmax=1760).valid.any()
    assert not extract_brightness(y).valid.any()


def test_loudness_is_rms_and_follows_an_amplitude_ramp():
    # synthetic 440 Hz sine, peak amplitude ramps 0.1 -> 0.4: RMS = peak / sqrt(2)
    t = np.arange(int(4 * SR)) / SR
    peak = 0.1 + 0.3 * t / 4
    y = (peak * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    s = extract_loudness(y)
    sel = (s.t > 0.3) & (s.t < 3.7)
    ratio = s.x[sel] / (0.1 + 0.3 * s.t[sel] / 4)
    assert ratio == pytest.approx(1 / np.sqrt(2), rel=0.03)


def test_loudness_ignores_pitch_changes():
    _, y = tone(lambda t: 220 * 4 ** (t / 4.0), 4.0, amp=0.3)
    s = extract_loudness(y)
    v = s.x[(s.t > 0.3) & (s.t < 3.7)]
    assert np.ptp(v) / np.mean(v) < 0.05


def test_brightness_rises_when_upper_partials_grow():
    # synthetic: 220 Hz fundamental plus a 1760 Hz partial that grows 0 -> 0.2 over 4 s
    t = np.arange(int(4 * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * 220 * t) + (0.2 * t / 4) * np.sin(2 * np.pi * 1760 * t)
    s = extract_brightness(y.astype(np.float32))
    v = s.x[(s.t > 0.2) & (s.t < 3.8)]
    assert v[-1] > 2 * v[0]
    assert np.all(np.diff(np.convolve(v, np.ones(15) / 15, "valid")) > -1.0)


def click_train(times, dur):
    y = np.zeros(int(dur * SR), dtype=np.float32)
    n = int(0.01 * SR)
    burst = (
        0.5 * np.sin(2 * np.pi * 1000 * np.arange(n) / SR) * np.exp(-np.arange(n) / (0.003 * SR))
    )
    for tt in times:
        i = int(tt * SR)
        y[i : i + n] += burst.astype(np.float32)[: len(y) - i]
    return y


def test_onsets_are_found_at_the_click_times():
    times = np.arange(0.5, 9.5, 0.4)  # synthetic: 2.5 clicks per second
    on = detect_onsets(click_train(times, 10.0))
    assert len(on) == len(times)
    assert np.max(np.abs(on - times)) < 0.02


def test_tempo_follows_a_speed_up():
    # synthetic click train whose rate rises linearly from 2 to 8 per second over 20 s
    times, t = [], 0.5
    while t < 19.5:
        times.append(t)
        t += 1 / (2 + 6 * t / 20)
    s = extract_tempo(click_train(times, 20.0))
    truth = 2 + 6 * s.t / 20
    assert np.median(np.abs(s.x - truth) / truth) < 0.05
    assert np.all(np.diff(np.convolve(s.x, np.ones(9) / 9, "valid")) > -0.3)


def test_tempo_from_onsets_arithmetic():
    s = tempo_from_onsets(np.array([0.0, 0.5, 1.5, 1.75]))
    assert s.t.tolist() == [0.0, 0.5, 1.5]
    assert s.x.tolist() == pytest.approx([2.0, 1.0, 4.0])
    assert tempo_from_onsets(np.array([1.0])).x.size == 0


def test_resample_to_analysis_rate_keeps_length_ratio():
    y = np.zeros(48000, dtype=np.float32)
    assert len(to_analysis_rate(y, 48000)) == pytest.approx(22050, abs=2)
    assert to_analysis_rate(y[:22050], SR).shape == (22050,)
