"""Scoring logic on SYNTHETIC series built from the declared mapping (no audio, no browser).

Each case constructs what a measurement would look like for one kind of fault and asserts the
verdict and the primary reason. Series have the frame spacing of the real extractor.
"""

from dataclasses import replace

import numpy as np
import pytest

from sonicheck.data import load_noaa_csv
from sonicheck.extract import Series
from sonicheck.score import expected_at, score_channel

STEP = 512 / 22050
T = np.arange(0, 60, STEP)


def series_from(x, t=T, name="x"):
    return Series(np.asarray(t), np.asarray(x, dtype=float), name, "")


def pitch_case(m, noaa, fn, ch=None):
    ch = ch or m.channels[0]
    x = fn(T, ch, m)
    return score_channel(ch, m, noaa.values, series_from(x))


def exp(ch, m, noaa, t):
    return expected_at(ch, noaa.values, m, t)


def test_perfect_pitch_passes_with_small_noise(pitch_mapping, noaa, rng):
    rep = pitch_case(
        pitch_mapping,
        noaa,
        lambda t, ch, m: exp(ch, m, noaa, t) * 2 ** rng.normal(0, 0.004, len(t)),
    )
    assert rep.passed, rep.failures
    assert rep.primary_reason is None
    assert abs(rep.lag_s) < 0.05
    assert not rep.drift_windows


def test_reversed_pitch(pitch_mapping, noaa):
    ch = pitch_mapping.channels[0]
    flipped = replace(ch, polarity="negative")
    rep = pitch_case(pitch_mapping, noaa, lambda t, c, m: exp(flipped, m, noaa, t))
    assert rep.primary_reason == "REVERSED"


def test_flat_pitch_is_no_variation(pitch_mapping, noaa):
    rep = pitch_case(pitch_mapping, noaa, lambda t, c, m: np.full_like(t, 440.0))
    assert rep.primary_reason == "NO_VARIATION"


def test_clipped_pitch_is_saturation_and_flags_drift_windows(pitch_mapping, noaa):
    def fn(t, ch, m):
        d = np.minimum(np.interp(t, m.time.sample_times(len(noaa)), noaa.values), 390.0)
        return ch.to_output(d)

    rep = pitch_case(pitch_mapping, noaa, fn)
    assert rep.primary_reason == "SATURATION"
    assert rep.drift_windows
    assert sum(w.stuck for w in rep.drift_windows) >= 2
    last = max(rep.drift_windows, key=lambda w: w.audio_end_s)
    assert last.audio_end_s > 55  # the flagged windows reach the end of the record


@pytest.mark.parametrize("delay", [1.0, 3.0, -2.0])
def test_constant_delay_is_time_offset(pitch_mapping, noaa, delay):
    rep = pitch_case(pitch_mapping, noaa, lambda t, ch, m: exp(ch, m, noaa, t - delay))
    assert rep.primary_reason == "TIME_OFFSET"
    assert rep.lag_s == pytest.approx(delay, abs=0.08)


def test_wrong_speed_is_time_drift(pitch_mapping, noaa):
    def fn(t, ch, m):
        s = m.time.audio_start_s
        return exp(ch, m, noaa, s + (t - s) / 1.056)  # plays 5.6 % slow

    rep = pitch_case(pitch_mapping, noaa, fn)
    assert rep.primary_reason == "TIME_DRIFT"
    lags = rep.segment_lags_s
    assert lags[-1] - lags[0] == pytest.approx(0.056 * 58 * 0.8, abs=0.6)


def test_linear_hz_where_log_is_declared_is_scale_mismatch(pitch_mapping, noaa):
    ch = pitch_mapping.channels[0]
    lin = replace(ch, scale="linear")
    rep = pitch_case(pitch_mapping, noaa, lambda t, c, m: exp(lin, m, noaa, t))
    assert rep.primary_reason == "SCALE_MISMATCH"
    assert np.isnan(rep.lag_s)  # a delay fitted to a mis-scaled curve is not reported
    alt = next(c for c in rep.checks if c.name == "alt_scale_nrmse")
    assert alt.value < 0.01


def test_deseasonalized_series_loses_detail(pitch_mapping, noaa):
    deseason = load_noaa_csv(column="deseasonalized")

    def fn(t, ch, m):
        return ch.to_output(np.interp(t, m.time.sample_times(len(deseason)), deseason.values))

    rep = pitch_case(pitch_mapping, noaa, fn)
    assert rep.primary_reason == "DETAIL_LOST"
    d = next(c for c in rep.checks if c.name == "detail_corr")
    assert d.value < 0.5
    # trend, rank correlation and size of the error all look fine: only the detail check catches it
    assert next(c for c in rep.checks if c.name == "spearman_signed").passed
    assert next(c for c in rep.checks if c.name == "nrmse").passed


def test_mostly_unvoiced_is_low_coverage(pitch_mapping, noaa):
    ch = pitch_mapping.channels[0]
    x = exp(ch, pitch_mapping, noaa, T)
    x[: int(0.5 * len(x))] = np.nan
    rep = score_channel(ch, pitch_mapping, noaa.values, series_from(x))
    assert rep.primary_reason == "LOW_COVERAGE"


def test_loudness_accepts_any_waveform_gain(fm_mapping, noaa):
    ch = fm_mapping.channels[1]
    for k in (0.707, 0.577, 1.0):  # sine, triangle, full-scale peak
        rep = score_channel(
            ch, fm_mapping, noaa.values, series_from(k * exp(ch, fm_mapping, noaa, T))
        )
        assert rep.passed, (k, rep.failures)
        assert rep.calibration_params["gain"] == pytest.approx(k, rel=0.02)


def test_loudness_constant_and_delayed(fm_mapping, noaa):
    ch = fm_mapping.channels[1]
    flat = score_channel(ch, fm_mapping, noaa.values, series_from(np.full_like(T, 0.2)))
    assert flat.primary_reason == "NO_VARIATION"
    late = score_channel(
        ch, fm_mapping, noaa.values, series_from(0.7 * exp(ch, fm_mapping, noaa, T - 0.30))
    )
    assert late.primary_reason == "TIME_OFFSET"
    assert late.lag_s == pytest.approx(0.30, abs=0.08)


def test_brightness_allows_a_monotone_nonlinear_response(fm_mapping, noaa):
    ch = fm_mapping.channels[0]
    e = exp(ch, fm_mapping, noaa, T)  # modulation index 0.5 .. 6
    centroid = 250 + 300 * np.sqrt(e)  # synthetic concave response, as a spectral centroid would be
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(centroid))
    assert rep.passed, (rep.failures, [(c.name, c.value) for c in rep.checks])


def test_brightness_delay_is_found_from_seasonal_detail_despite_the_response(fm_mapping, noaa):
    ch = fm_mapping.channels[0]
    e = exp(ch, fm_mapping, noaa, T - 0.30)
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(250 + 300 * np.sqrt(e)))
    assert rep.primary_reason == "TIME_OFFSET"
    assert rep.lag_s == pytest.approx(0.30, abs=0.08)


def test_known_limit_relative_dimension_delay_of_one_seasonal_cycle_is_invisible(fm_mapping, noaa):
    """A delay of exactly one 12-month cycle (0.85 s) cannot be seen on a relative dimension:
    the seasonal detail lines up again and the trend is absorbed by the unknown response.
    This test documents the limit (README, Limitations); it is not a feature."""
    ch = fm_mapping.channels[0]
    period = 12 * 58 / 822
    e = exp(ch, fm_mapping, noaa, T - period)
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(250 + 300 * np.sqrt(e)))
    assert rep.passed
    lag_check = next(c for c in rep.checks if c.name == "lag_s")
    assert "cannot be detected" in lag_check.note


def test_known_limit_relative_dimension_delay_size_is_aliased_modulo_one_cycle(fm_mapping, noaa):
    """On a relative dimension a delay is only known modulo one 12-month cycle (0.85 s): a
    0.5 s delay is flagged, but with the wrong size (the search covers +-0.42 s), and a delay of
    two whole cycles (1.7 s) passes unseen. Documents the limit (README, Limitations)."""
    ch = fm_mapping.channels[0]
    period = 12 * 58 / 822
    e = exp(ch, fm_mapping, noaa, T - 0.5)
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(250 + 300 * np.sqrt(e)))
    assert not rep.passed
    lag = next(c for c in rep.checks if c.name == "lag_s").value
    assert lag is not None and abs(lag - 0.5) > 0.1  # flagged, but the reported size is wrong
    e2 = exp(ch, fm_mapping, noaa, T - 2 * period)
    rep2 = score_channel(ch, fm_mapping, noaa.values, series_from(250 + 300 * np.sqrt(e2)))
    assert rep2.passed


def test_brightness_nearly_constant_is_no_variation_even_if_ranks_agree(fm_mapping, noaa):
    ch = fm_mapping.channels[0]
    e = exp(ch, fm_mapping, noaa, T)
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(533.0 + 0.01 * e))
    assert next(c for c in rep.checks if c.name == "spearman_signed").passed  # ranks look perfect
    assert rep.primary_reason == "NO_VARIATION"


def onset_series(m, noaa, ch, reverse=False, delay=0.0):
    times, t = [], m.time.audio_start_s
    while t < m.time.audio_end_s:
        times.append(t)
        d = np.interp(t - delay, m.time.sample_times(len(noaa)), noaa.values)
        n = np.clip((d - ch.data_range[0]) / (ch.data_range[1] - ch.data_range[0]), 0, 1)
        n = 1 - n if reverse else n
        t += 1 / (ch.output_range[0] + n * (ch.output_range[1] - ch.output_range[0]))
    times = np.array(times)
    return Series(times[:-1], 1 / np.diff(times), "tempo", "events per second")


def test_tempo_pass_reverse_and_no_monthly_checks(tempo_mapping, noaa):
    ch = tempo_mapping.channels[0]
    ok = score_channel(ch, tempo_mapping, noaa.values, onset_series(tempo_mapping, noaa, ch))
    assert ok.passed, ok.failures
    assert next(c for c in ok.checks if c.name == "detail_corr").value is None
    rev = score_channel(
        ch, tempo_mapping, noaa.values, onset_series(tempo_mapping, noaa, ch, reverse=True)
    )
    assert rev.primary_reason == "REVERSED"


def test_report_is_json_serialisable_with_strict_json(pitch_mapping, noaa):
    import json

    from sonicheck.checker import _clean

    rep = pitch_case(pitch_mapping, noaa, lambda t, c, m: np.full_like(t, 440.0))
    json.dumps(_clean(rep.to_dict()), allow_nan=False)
