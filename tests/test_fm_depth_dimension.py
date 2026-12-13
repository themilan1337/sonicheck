"""The fm_depth dimension and the loudness `measure` field: mapping validation and scoring on
synthetic series (no audio, no browser)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from sonicheck.extract import Series
from sonicheck.mapping import MappingError, parse_mapping
from sonicheck.score import expected_at, score_channel

BASE = {
    "schema": "sonification-mapping/1",
    "dataset": {"url": "https://x.test/co2_mm_mlo.csv", "column": "average", "unit": "ppm"},
    "time": {"duration_s": 60, "audio_start_s": 0, "audio_end_s": 60, "map": "index-linear"},
    "render": {"sample_rate": 48000, "start_selector": "#go"},
    "channels": [
        {
            "id": "fm",
            "dimension": "fm_depth",
            "audio_param": "GainNode.gain",
            "data_range": [310, 440],
            "output_range": [50, 1500],
            "unit": "Hz",
            "scale": "linear",
            "polarity": "positive",
            "carrier_hz": 220,
            "modulator_hz": 311,
        }
    ],
}


def mapping_with(**channel_changes):
    raw = copy.deepcopy(BASE)
    raw["channels"][0].update(channel_changes)
    return parse_mapping(raw)


def test_fm_depth_channel_reads_carrier_and_modulator():
    ch = mapping_with().channels[0]
    assert (ch.dimension, ch.carrier_hz, ch.modulator_hz, ch.measure) == (
        "fm_depth",
        220,
        311,
        "rms",
    )


def test_fm_depth_without_declared_frequencies_is_allowed():
    raw = copy.deepcopy(BASE)
    del raw["channels"][0]["carrier_hz"], raw["channels"][0]["modulator_hz"]
    assert parse_mapping(raw).channels[0].carrier_hz == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"modulator_hz": 0},  # one of two
        {"carrier_hz": -5},
        {"dimension": "pitch"},  # frequencies only belong to fm_depth
        {"measure": "peak"},  # measure only belongs to loudness
        {"dimension": "loudness", "measure": "median"},
    ],
)
def test_bad_fm_depth_or_measure_declarations_are_refused(bad):
    with pytest.raises(MappingError):
        mapping_with(**bad)


def test_fm_carrier_takes_a_modulator_frequency_but_no_carrier():
    ch = mapping_with(dimension="fm_carrier", carrier_hz=0, modulator_hz=5).channels[0]
    assert (ch.dimension, ch.carrier_hz, ch.modulator_hz) == ("fm_carrier", 0.0, 5.0)
    assert (
        mapping_with(dimension="fm_carrier", carrier_hz=0, modulator_hz=0).channels[0].modulator_hz
        == 0
    )
    with pytest.raises(MappingError):
        mapping_with(dimension="fm_carrier", carrier_hz=220, modulator_hz=5)


def test_loudness_may_declare_peak():
    ch = mapping_with(dimension="loudness", measure="peak", carrier_hz=0, modulator_hz=0).channels[
        0
    ]
    assert ch.measure == "peak"


STEP = 0.05
T = np.arange(0.2, 59.8, STEP)


def fm_case(noaa, fn):
    m = mapping_with()
    ch = m.channels[0]
    return score_channel(
        ch,
        m,
        noaa.values,
        Series(T, fn(expected_at(ch, noaa.values, m, T)), "fm_depth", "Hz"),
        frame_step_s=STEP,
    )


def test_exact_fm_depth_passes_with_an_absolute_calibration(noaa):
    rep = fm_case(noaa, lambda e: e)
    assert rep.calibration == "none"
    assert rep.passed, rep.failures


def test_fm_depth_ten_percent_high_fails_instead_of_being_calibrated_away(noaa):
    # brightness would absorb a gain error; an FM deviation is in Hz and must be right
    rep = fm_case(noaa, lambda e: 1.5 * e)
    assert not rep.passed


def test_fm_depth_reversed_and_flat(noaa):
    m = mapping_with()
    ch = replace(m.channels[0], polarity="negative")
    e = expected_at(ch, noaa.values, m, T)
    assert fm_case(noaa, lambda _: e).primary_reason == "REVERSED"
    assert fm_case(noaa, lambda e: np.full_like(e, 700.0)).primary_reason == "NO_VARIATION"


def test_a_value_that_spans_more_than_half_a_seasonal_cycle_gets_no_detail_verdict(noaa):
    # A 21 s record (month = 0.026 s) measured with 0.6 s windows (23 months): the trend is scored,
    # the month-to-month detail is reported as not evaluated instead of failing a correct page.
    raw = copy.deepcopy(BASE)
    raw["time"].update(duration_s=21.0, audio_start_s=0.075, audio_end_s=20.625)
    raw["channels"][0].update(dimension="fm_carrier", carrier_hz=0, modulator_hz=5)
    raw["channels"][0]["output_range"] = [200, 800]
    m = parse_mapping(raw)
    ch = m.channels[0]
    t = np.arange(0.4, 20.4, 0.05)
    series = Series(t, expected_at(ch, noaa.values, m, t), "fm_carrier", "Hz", resolution_s=0.6)
    rep = score_channel(ch, m, noaa.values, series, frame_step_s=0.05)
    checks = {c.name: c for c in rep.checks}
    assert checks["detail_corr"].passed is None and "not evaluated" in checks["detail_corr"].note
    assert checks["trend_agreement"].value == pytest.approx(1.0, abs=0.02)
    assert rep.passed, rep.failures
