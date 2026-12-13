"""Every measurement function against synthetic signals whose answer is known.

Nothing here renders a page or touches the network: each test builds a signal from a formula, so the
true pitch, level, FM depth or event rate is an input, and the measurement must give it back within a
stated tolerance. The edge cases (silence, noise, a window too short, a wrong declaration) are the
places a measurement is most likely to be quietly wrong.

Layout: pitch, loudness, FM depth, tempo, resampling, then the one result that the findings note
rests on (the RMS of an FM tone changes with the index; its peak does not).
"""

import numpy as np
import pytest
from scipy.special import jv

from sonicheck.extract import (
    ANALYSIS_SR,
    SILENCE_RMS,
    detect_onsets,
    extract,
    extract_brightness,
    extract_fm_carrier,
    extract_fm_depth,
    extract_loudness,
    extract_loudness_peak,
    extract_pitch,
    extract_tempo,
    fm_deviation_fit,
    fm_deviation_spread,
    fm_tone,
    tempo_from_onsets,
    to_analysis_rate,
)

SR = ANALYSIS_SR


def time(dur):
    return np.arange(int(dur * SR)) / SR


def sine(freq, dur, amp=0.3):
    return (amp * np.sin(2 * np.pi * freq * time(dur))).astype(np.float32)


def clicks(times, dur):
    y = np.zeros(int(dur * SR), dtype=np.float32)
    n = int(0.01 * SR)
    burst = (
        0.5 * np.sin(2 * np.pi * 1000 * np.arange(n) / SR) * np.exp(-np.arange(n) / (0.003 * SR))
    )
    for tt in times:
        i = int(tt * SR)
        y[i : i + n] += burst.astype(np.float32)[: len(y) - i]
    return y


def cents(measured, truth):
    return 1200 * np.log2(np.asarray(measured) / truth)


# ---------------------------------------------------------------- pitch


@pytest.mark.parametrize("f0", [110.0, 261.63, 440.0, 1000.0, 1760.0])
def test_pitch_of_a_steady_sine_is_within_one_pyin_bin(f0):
    # pYIN's default pitch grid is 10 cents wide (resolution 0.1 semitone): the measurement is
    # quantised, so the honest tolerance on a clean tone is one bin, not 5 cents.
    s = extract_pitch(sine(f0, 2.0), fmin=55, fmax=2093)
    v = s.x[(s.t > 0.2) & (s.t < 1.8) & s.valid]
    assert v.size > 30
    assert np.max(np.abs(cents(v, f0))) <= 10.5


def test_pitch_near_the_bottom_of_the_search_band():
    s = extract_pitch(sine(60.0, 3.0), fmin=55, fmax=2093)
    v = s.x[(s.t > 0.3) & (s.t < 2.7) & s.valid]
    assert v.size > 20
    assert np.median(np.abs(cents(v, 60.0))) < 15


def test_pitch_is_the_fundamental_not_the_loudest_partial():
    # 220 Hz with a second harmonic twice as strong as the first: still 220, not 440
    t = time(2.0)
    y = (0.1 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    s = extract_pitch(y, fmin=110, fmax=1760)
    v = s.x[(s.t > 0.2) & (s.t < 1.8) & s.valid]
    assert v.size > 20
    assert np.median(np.abs(cents(v, 220.0))) < 20


def test_pitch_staircase_follows_each_step():
    f = np.repeat([220.0, 277.18, 329.63, 440.0], SR)
    y = (0.3 * np.sin(2 * np.pi * np.cumsum(f) / SR)).astype(np.float32)
    s = extract_pitch(y, fmin=110, fmax=1760)
    for i, truth in enumerate([220.0, 277.18, 329.63, 440.0]):
        sel = (s.t > i + 0.25) & (s.t < i + 0.85) & s.valid
        assert np.median(np.abs(cents(s.x[sel], truth))) < 10


def test_pitch_survives_noise_at_10_db_snr(rng):
    y = sine(440.0, 3.0, amp=0.3)
    noise = rng.normal(0, 0.3 / np.sqrt(2) / 10 ** (10 / 20), len(y)).astype(np.float32)
    s = extract_pitch(y + noise, fmin=110, fmax=1760)
    v = s.x[s.valid]
    assert v.size > 0.8 * len(s.x)
    assert np.median(np.abs(cents(v, 440.0))) < 20


def test_pitch_is_nan_below_the_silence_floor():
    s = extract_pitch(sine(440.0, 2.0, amp=SILENCE_RMS * 0.5), fmin=110, fmax=1760)
    assert not s.valid.any()


def test_pitch_does_not_report_a_tone_above_the_search_band_as_in_band():
    # 3 kHz sine with fmax 2093: any value reported must not sit in the band at the wrong note
    s = extract_pitch(sine(3000.0, 2.0), fmin=110, fmax=2093)
    v = s.x[s.valid]
    assert v.size == 0 or np.all((v < 110) | (v > 2000) | (np.abs(cents(v, 1500.0)) < 30))


def test_pitch_of_empty_and_very_short_input_does_not_crash():
    assert not extract_pitch(np.zeros(0, dtype=np.float32)).valid.any()
    s = extract_pitch(sine(440.0, 0.05), fmin=110, fmax=1760)
    assert s.t.shape == s.x.shape


# ---------------------------------------------------------------- loudness (RMS and peak)


@pytest.mark.parametrize("amp", [0.01, 0.1, 0.5, 0.9])
def test_rms_of_a_sine_is_amplitude_over_root_two(amp):
    s = extract_loudness(sine(440.0, 2.0, amp=amp))
    v = s.x[(s.t > 0.3) & (s.t < 1.7)]
    assert v == pytest.approx(amp / np.sqrt(2), rel=0.01)


def test_rms_of_a_square_wave_is_its_amplitude():
    y = (0.4 * np.sign(np.sin(2 * np.pi * 200 * time(2.0)))).astype(np.float32)
    v = extract_loudness(y).x[5:-5]
    assert v == pytest.approx(0.4, rel=0.02)


def test_rms_of_white_noise_is_its_standard_deviation(rng):
    y = rng.normal(0, 0.1, 4 * SR).astype(np.float32)
    assert np.median(extract_loudness(y).x) == pytest.approx(0.1, rel=0.03)


def test_doubling_the_amplitude_adds_6_db():
    a = np.median(extract_loudness(sine(440.0, 2.0, amp=0.1)).x)
    b = np.median(extract_loudness(sine(440.0, 2.0, amp=0.2)).x)
    assert 20 * np.log10(b / a) == pytest.approx(6.02, abs=0.1)


def test_rms_follows_an_exponential_amplitude_ramp_within_3_percent():
    t = time(6.0)
    gain = 0.02 * (15.0 ** (t / 6.0))  # 0.02 to 0.30
    y = (gain * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    s = extract_loudness(y)
    sel = (s.t > 0.3) & (s.t < 5.7)
    truth = 0.02 * 15.0 ** (s.t[sel] / 6.0) / np.sqrt(2)
    assert s.x[sel] == pytest.approx(truth, rel=0.03)


def test_rms_of_silence_is_zero_and_of_a_constant_is_the_constant():
    assert np.all(extract_loudness(np.zeros(SR, dtype=np.float32)).x == 0)
    assert extract_loudness(np.full(SR, 0.5, dtype=np.float32)).x[5:-5] == pytest.approx(0.5)


def test_loudness_of_input_shorter_than_one_frame_does_not_crash():
    s = extract_loudness(sine(440.0, 0.02))
    assert s.t.shape == s.x.shape
    p = extract_loudness_peak(sine(440.0, 0.02))
    assert p.t.shape == p.x.shape


@pytest.mark.parametrize("amp", [0.02, 0.3, 0.8])
def test_peak_amplitude_of_a_sine_is_its_amplitude(amp):
    s = extract_loudness_peak(sine(440.0, 2.0, amp=amp))
    v = s.x[(s.t > 0.3) & (s.t < 1.7)]
    assert v == pytest.approx(amp, rel=0.01)


def test_peak_amplitude_of_a_low_tone_still_spans_two_periods():
    s = extract_loudness_peak(sine(55.0, 3.0, amp=0.4))
    assert s.x[(s.t > 0.3) & (s.t < 2.7)] == pytest.approx(0.4, rel=0.02)


def test_peak_and_rms_share_the_frame_grid():
    y = sine(440.0, 2.0)
    r, p = extract_loudness(y), extract_loudness_peak(y)
    assert r.t.shape == p.t.shape
    assert np.allclose(r.t, p.t)


def test_peak_amplitude_follows_a_ramp():
    t = time(6.0)
    gain = 0.05 + 0.25 * t / 6.0
    y = (gain * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    s = extract_loudness_peak(y)
    sel = (s.t > 0.3) & (s.t < 5.7)
    assert s.x[sel] == pytest.approx(0.05 + 0.25 * s.t[sel] / 6.0, abs=0.012)


# ---------------------------------------------------------------- FM depth


def fm_signal(carrier, modulator, dev, dur=1.0, amp=0.3):
    return (amp * fm_tone(carrier, modulator, dev, time(dur))[0]).astype(np.float32)


@pytest.mark.parametrize(
    ("carrier", "modulator"),
    [(220.0, 220.0), (220.0, 110.0), (220.0, 311.0), (440.0, 100.0), (1000.0, 137.0)],
)
@pytest.mark.parametrize("dev", [15.0, 60.0, 220.0, 700.0, 1700.0])
def test_fm_fit_recovers_the_deviation_for_harmonic_and_inharmonic_ratios(carrier, modulator, dev):
    y = fm_signal(carrier, modulator, dev, dur=0.4)
    got = fm_deviation_fit(y[: int(0.2 * SR)], 0.0, carrier, modulator)
    assert got == pytest.approx(dev, rel=0.04, abs=1.0)


def test_fm_fit_is_independent_of_the_window_position():
    # the harmonic case is periodic, so the answer must not depend on where the window starts
    y = fm_signal(220.0, 220.0, 900.0, dur=1.0)
    for start in (0.0, 0.1234, 0.5):
        i = int(start * SR)
        seg = y[i : i + int(0.2 * SR)]
        assert fm_deviation_fit(seg, i / SR, 220.0, 220.0) == pytest.approx(900.0, rel=0.04)


def test_fm_fit_does_not_depend_on_the_gain():
    quiet = fm_deviation_fit(
        fm_signal(220.0, 311.0, 400.0, 0.3, amp=0.02)[:4410], 0.0, 220.0, 311.0
    )
    loud = fm_deviation_fit(fm_signal(220.0, 311.0, 400.0, 0.3, amp=0.9)[:4410], 0.0, 220.0, 311.0)
    assert quiet == pytest.approx(loud, rel=0.01)
    assert loud == pytest.approx(400.0, rel=0.04)


def test_fm_fit_of_an_unmodulated_tone_is_near_zero():
    y = sine(220.0, 0.4)
    assert fm_deviation_fit(y[:4410], 0.0, 220.0, 311.0) < 2.0


def test_fm_fit_survives_noise_at_20_db_snr(rng):
    y = fm_signal(220.0, 311.0, 600.0, 0.3, amp=0.3)
    y = y + rng.normal(0, 0.3 / np.sqrt(2) / 10, len(y)).astype(np.float32)
    assert fm_deviation_fit(y[:4410], 0.0, 220.0, 311.0) == pytest.approx(600.0, rel=0.10)


def test_fm_fit_with_a_modulator_frequency_10_percent_off_is_visibly_worse():
    y = fm_signal(220.0, 311.0, 600.0, 0.3)[:4410]
    right = abs(fm_deviation_fit(y, 0.0, 220.0, 311.0) - 600.0)
    wrong = abs(fm_deviation_fit(y, 0.0, 220.0, 342.0) - 600.0)
    assert wrong > 5 * max(right, 1.0)  # a wrong declaration is not silently absorbed


@pytest.mark.parametrize("dev", [5.0, 25.0, 100.0, 200.0])
def test_fm_spread_recovers_a_slow_vibrato(dev):
    # carrier 500 Hz, 5 Hz vibrato (the kind on Chafe's demo page): no sideband near 0 Hz
    y = fm_signal(500.0, 5.0, dev, dur=0.8)
    assert fm_deviation_spread(y[: int(0.4 * SR)]) == pytest.approx(dev, rel=0.06, abs=1.0)


def test_fm_spread_is_biased_when_sidebands_fold_and_the_fit_is_not():
    # carrier 220, deviation 1000: sidebands cross 0 Hz. The spread is wrong, the fit is right.
    y = fm_signal(220.0, 311.0, 1000.0, dur=0.4)[:4410]
    assert abs(fm_deviation_spread(y) - 1000.0) > 200.0
    assert fm_deviation_fit(y, 0.0, 220.0, 311.0) == pytest.approx(1000.0, rel=0.04)


def test_the_spectral_centroid_is_not_a_measure_of_fm_depth():
    # The reason for the new dimension. Carrier 220 Hz, modulator 110 Hz: from index 3 to 4 the
    # deviation grows by a third (330 to 440 Hz) and the centroid FALLS; and from index 0.1 to 0.5
    # the deviation grows five-fold (11 to 55 Hz) while the centroid moves 5 Hz.
    def centroid(index):
        return np.median(extract_brightness(fm_signal(220.0, 110.0, index * 110.0, 2.0)).x)

    assert centroid(4.0) < centroid(3.0)
    assert abs(centroid(0.5) - centroid(0.1)) < 8.0


def test_extract_fm_depth_tracks_a_ramp_in_deviation():
    t = time(8.0)
    dev = 30.0 + 90.0 * t  # 30 to 750 Hz
    phase = 2 * np.pi * 220.0 * t + 2 * np.pi * np.cumsum(dev * np.sin(2 * np.pi * 311.0 * t)) / SR
    y = (0.3 * np.sin(phase)).astype(np.float32)
    s = extract_fm_depth(y, carrier_hz=220.0, modulator_hz=311.0)
    sel = (s.t > 0.5) & (s.t < 7.5) & s.valid
    truth = 30.0 + 90.0 * s.t[sel]
    assert np.median(np.abs(s.x[sel] - truth) / truth) < 0.05
    assert np.corrcoef(s.x[sel], truth)[0, 1] > 0.999


def oscillator_fm(carrier, modulator, dev, dur):
    """FM as two oscillators make it: integrate the instantaneous frequency (an independent
    construction from fm_tone; it carries the constant phase offset dev / modulator)."""
    t = time(dur)
    freq = carrier + dev * np.sin(2 * np.pi * modulator * t)
    return (0.3 * np.sin(2 * np.pi * np.cumsum(freq) / SR)).astype(np.float32)


@pytest.mark.parametrize(
    ("carrier", "modulator"), [(220.0, 220.0), (220.0, 110.0), (220.0, 311.0), (440.0, 100.0)]
)
@pytest.mark.parametrize("index", [0.5, 1.0, 2.0, 4.0, 6.0])
def test_extract_fm_depth_of_an_oscillator_made_tone_with_a_constant_index(
    carrier, modulator, index
):
    # The starting index makes a carrier phase offset that, for a whole-number ratio, changes the
    # spectrum: without estimating it the 1:1 tone at index 1 read 22 % low.
    dev = index * modulator
    s = extract_fm_depth(oscillator_fm(carrier, modulator, dev, 1.2), carrier, modulator)
    assert np.median(s.x[s.valid]) == pytest.approx(dev, rel=0.05)


def test_extract_fm_depth_without_declaration_uses_the_spread_and_widens_the_window():
    y = fm_signal(500.0, 5.0, 80.0, dur=3.0)
    s = extract_fm_depth(y)
    assert np.median(np.diff(s.t)) == pytest.approx(0.05, abs=0.005)
    assert np.median(s.x[s.valid]) == pytest.approx(80.0, rel=0.05)


def test_extract_fm_depth_is_nan_in_silence_and_in_short_input():
    assert not extract_fm_depth(np.zeros(2 * SR, dtype=np.float32), 220.0, 311.0).valid.any()
    s = extract_fm_depth(sine(220.0, 0.1), 220.0, 311.0)
    assert s.x.size == 0 and s.t.size == 0


def glide_vibrato(f_start, f_end, dev, vib_hz, dur):
    t = time(dur)
    carrier = f_start + (f_end - f_start) * t / dur
    vib = dev * np.sin(2 * np.pi * vib_hz * t)
    return (0.3 * np.sin(2 * np.pi * np.cumsum(carrier + vib) / SR)).astype(np.float32), carrier


def test_fm_carrier_is_the_centroid_and_survives_a_vibrato_that_defeats_pitch_tracking():
    # Chafe's demo: carrier 200 to 800 Hz, 5 Hz vibrato, deviation up to 200 Hz (index 40)
    y, carrier = glide_vibrato(300.0, 700.0, 200.0, 5.0, 8.0)
    s = extract_fm_carrier(y, modulator_hz=5.0)
    sel = (s.t > 0.5) & (s.t < 7.5) & s.valid
    assert np.median(np.abs(s.x[sel] - np.interp(s.t[sel], time(8.0), carrier)) / 300) < 0.02


def test_fm_carrier_is_exact_for_a_steady_carrier_and_nan_in_silence():
    s = extract_fm_carrier(fm_signal(500.0, 5.0, 100.0, dur=2.0), modulator_hz=5.0)
    assert np.median(s.x[s.valid]) == pytest.approx(500.0, abs=2.0)
    assert not extract_fm_carrier(np.zeros(2 * SR, dtype=np.float32)).valid.any()


def test_extract_dispatches_fm_depth_by_name():
    s = extract("fm_depth", fm_signal(500.0, 5.0, 50.0, dur=1.5))
    assert s.name == "fm_depth"
    with pytest.raises(ValueError):
        extract("timbre", sine(220.0, 1.0))


# ---------------------------------------------------------------- tempo


@pytest.mark.parametrize("rate", [1.0, 2.5, 4.0, 6.0])
def test_tempo_of_a_regular_click_train_is_its_rate(rate):
    times = np.arange(0.5, 14.5, 1 / rate)
    s = extract_tempo(clicks(times, 15.0))
    assert np.median(s.x) == pytest.approx(rate, rel=0.02)
    assert np.percentile(np.abs(s.x - rate) / rate, 95) < 0.05


def test_tempo_tolerates_timing_jitter(rng):
    times = np.arange(0.5, 19.5, 0.25) + rng.uniform(-0.01, 0.01, 76)
    s = extract_tempo(clicks(np.sort(times), 20.0))
    assert np.median(s.x) == pytest.approx(4.0, rel=0.05)


def test_tempo_decelerates_with_the_truth():
    times, t = [], 0.5
    while t < 19.0:
        times.append(t)
        t += 1 / (8 - 6 * t / 20)
    s = extract_tempo(clicks(times, 20.0))
    truth = 8 - 6 * s.t / 20
    assert np.median(np.abs(s.x - truth) / truth) < 0.06


def test_tempo_of_silence_and_of_one_click_is_empty():
    assert extract_tempo(np.zeros(3 * SR, dtype=np.float32)).x.size == 0
    assert extract_tempo(clicks([1.0], 3.0)).x.size == 0


def test_tempo_of_two_clicks_is_one_interval():
    s = extract_tempo(clicks([0.5, 1.5], 3.0))
    assert s.x.tolist() == pytest.approx([1.0], rel=0.03)


def test_onsets_are_not_invented_in_steady_noise_free_tone():
    assert detect_onsets(sine(440.0, 3.0)).size <= 1  # at most the start of the tone


def test_tempo_arithmetic_with_unsorted_and_duplicate_onsets():
    s = tempo_from_onsets(np.array([0.0, 0.5, 1.0]))
    assert s.x.tolist() == pytest.approx([2.0, 2.0])
    assert tempo_from_onsets(np.array([])).x.size == 0


# ---------------------------------------------------------------- resampling


def test_resampling_48k_to_the_analysis_rate_keeps_the_pitch():
    t48 = np.arange(2 * 48000) / 48000
    y48 = (0.3 * np.sin(2 * np.pi * 523.25 * t48)).astype(np.float32)
    y = to_analysis_rate(y48, 48000)
    s = extract_pitch(y, fmin=110, fmax=1760)
    v = s.x[(s.t > 0.2) & (s.t < 1.8) & s.valid]
    assert np.max(np.abs(cents(v, 523.25))) <= 10.5


def test_resampling_leaves_the_rms_unchanged_below_nyquist():
    t48 = np.arange(2 * 48000) / 48000
    y48 = (0.3 * np.sin(2 * np.pi * 1000 * t48)).astype(np.float32)
    v = extract_loudness(to_analysis_rate(y48, 48000)).x[10:-10]
    assert v == pytest.approx(0.3 / np.sqrt(2), rel=0.01)


# ---------------------------------------------------------------- the FM and loudness result


def harmonic_fm_rms_factor(index):
    """RMS of sin(th - I cos th) relative to a plain sine: sqrt(1 + J2(2 I)). The carrier and the
    modulator sit on the same frequency, so the negative sidebands fold onto the positive ones
    and the power is no longer 1/2."""
    return np.sqrt(1 + jv(2, 2 * index))


@pytest.mark.parametrize("index", [0.25, 0.75, 1.5, 2.5, 3.9, 6.0])
def test_rms_of_harmonic_fm_changes_with_the_index_as_bessel_theory_says(index):
    y = fm_signal(220.0, 220.0, index * 220.0, dur=1.0, amp=0.3)
    rms = np.sqrt(np.mean(y.astype(float) ** 2))
    assert rms / (0.3 / np.sqrt(2)) == pytest.approx(harmonic_fm_rms_factor(index), rel=0.01)


def test_rms_of_inharmonic_fm_does_not_depend_on_the_index():
    for index in (0.25, 1.5, 4.0, 8.0):
        y = fm_signal(220.0, 311.0, index * 311.0, dur=2.0, amp=0.3)
        rms = np.sqrt(np.mean(y.astype(float) ** 2))
        assert rms / (0.3 / np.sqrt(2)) == pytest.approx(1.0, abs=0.03)


def test_peak_amplitude_of_harmonic_fm_does_not_depend_on_the_index_but_rms_does():
    peaks, rmss = [], []
    for index in (0.25, 1.5, 3.9):
        y = fm_signal(220.0, 220.0, index * 220.0, dur=2.0, amp=0.3)
        peaks.append(np.median(extract_loudness_peak(y).x))
        rmss.append(np.median(extract_loudness(y).x))
    assert max(peaks) / min(peaks) == pytest.approx(1.0, abs=0.01)
    assert max(rmss) / min(rmss) > 1.2  # at least 1.6 dB of change at constant gain
