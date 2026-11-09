"""Helpers around the scorer, on synthetic inputs: code checks, smoothing, delay range, data layout."""

import numpy as np
import pytest

from sonicheck.checker import _smooth, automation_fidelity, code_checks
from sonicheck.extract import Series
from sonicheck.render import noaa_txt_from_csv
from sonicheck.score import _trimmed_range, expected_at

from .conftest import PAGES


def synthetic_log(param, times, values):
    return [
        {"param": param, "node": "N#1", "method": "linearRampToValueAtTime", "value": v, "time": t}
        for t, v in zip(times, values, strict=True)
    ]


def test_code_check_flags_a_declared_param_that_is_never_automated(pitch_mapping):
    log = synthetic_log("GainNode.gain", np.linspace(1, 59, 50), np.linspace(0.05, 0.35, 50))
    warns = code_checks(pitch_mapping, log)
    assert (
        len(warns) == 1
        and "never automated" in warns[0]
        and "GainNode.gain (50 values)" in warns[0]
    )


def test_code_check_flags_a_param_stuck_at_one_value(pitch_mapping):
    log = synthetic_log("OscillatorNode.frequency", np.linspace(1, 59, 50), [440.0] * 50)
    assert "only 1 distinct" in code_checks(pitch_mapping, log)[0]


def test_code_check_text_search_and_clean_case(pitch_mapping):
    log = synthetic_log(
        "OscillatorNode.frequency", np.linspace(1, 59, 50), np.linspace(220, 880, 50)
    )
    assert code_checks(pitch_mapping, log) == []
    html = "<script>gain.gain.setValueAtTime(1, 0)</script>"
    assert "text search" in code_checks(pitch_mapping, log, html)[0]


def test_automation_fidelity_follows_and_does_not_follow(pitch_mapping, noaa):
    ch = pitch_mapping.channels[0]
    t = pitch_mapping.time.sample_times(len(noaa))
    good = synthetic_log(ch.audio_param, t, expected_at(ch, noaa.values, pitch_mapping, t))
    note = automation_fidelity(pitch_mapping, noaa.values, good)[0]
    assert note.follows and "follow the declared mapping" in note.text
    flipped = synthetic_log(ch.audio_param, t, expected_at(ch, noaa.values, pitch_mapping, t)[::-1])
    bad = automation_fidelity(pitch_mapping, noaa.values, flipped)[0]
    assert not bad.follows and "do NOT follow" in bad.text
    assert automation_fidelity(pitch_mapping, noaa.values, good[:10]) == []  # too few events


def test_automation_fidelity_skips_ambiguous_shared_params(fm_mapping, noaa):
    log = synthetic_log("GainNode.gain", np.linspace(1, 59, 60), np.linspace(0.1, 0.4, 60))
    assert automation_fidelity(fm_mapping, noaa.values, log) == []


def test_smooth_removes_a_fast_wobble_and_keeps_the_trend():
    t = np.arange(0, 10, 0.0232)
    x = 200 + 40 * t + 60 * np.sin(2 * np.pi * 5 * t)  # trend plus 5 Hz wobble
    s = _smooth(Series(t, x, "pitch", "Hz"), 0.4)
    inner = slice(30, -30)
    assert np.max(np.abs(s.x[inner] - (200 + 40 * t[inner]))) < 15
    assert _smooth(Series(t, x), 0.0).x is not None and np.array_equal(
        _smooth(Series(t, x), 0).x, x
    )


def test_smooth_keeps_gaps():
    t = np.arange(0, 3, 0.0232)
    x = np.full_like(t, 300.0)
    x[40:60] = np.nan
    s = _smooth(Series(t, x), 0.3)
    assert np.isnan(s.x[45]) and s.x[10] == 300.0


def test_trimmed_range_ignores_one_unreliable_segment():
    assert _trimmed_range([0.0, 0.01, 0.0, 0.01, 0.3]) == pytest.approx(0.01)
    assert _trimmed_range([0.3, 0.9, 1.5, 2.1, 2.7]) > 1.5  # a steady drift still shows
    assert _trimmed_range([0.1, 0.2]) == pytest.approx(0.1)
    assert np.isnan(_trimmed_range([float("nan")]))


def test_txt_layout_has_the_columns_pages_parse(noaa):
    csv_text = (PAGES.parent / "data" / "noaa_gml" / "co2_mm_mlo.csv").read_text(encoding="utf-8")
    txt = noaa_txt_from_csv(csv_text)
    rows = [ln.split() for ln in txt.splitlines() if ln and not ln.startswith("#")]
    assert len(rows) == 823
    assert float(rows[0][3]) == pytest.approx(315.71) and rows[0][0] == "1958"
    assert float(rows[-1][3]) == pytest.approx(426.07)


def test_automation_fidelity_refuses_to_mix_two_nodes_of_the_same_kind(pitch_mapping, noaa):
    ch = pitch_mapping.channels[0]
    t = pitch_mapping.time.sample_times(len(noaa))
    one = synthetic_log(ch.audio_param, t, expected_at(ch, noaa.values, pitch_mapping, t))
    two = [dict(e, node="N#2") for e in one]
    assert automation_fidelity(pitch_mapping, noaa.values, one + two) == []


def test_automation_fidelity_bar_is_tight_a_five_percent_stretch_is_not_followed(
    pitch_mapping, noaa
):
    ch = pitch_mapping.channels[0]
    t = pitch_mapping.time.sample_times(len(noaa))
    s0 = pitch_mapping.time.audio_start_s
    stretched_times = s0 + (t - s0) * 1.056
    log = synthetic_log(
        ch.audio_param, stretched_times, expected_at(ch, noaa.values, pitch_mapping, t)
    )
    assert not automation_fidelity(pitch_mapping, noaa.values, log)[0].follows


def test_code_check_judges_tempo_by_timing_not_by_values(tempo_mapping):
    clicks = np.cumsum(np.full(100, 0.2))
    log = synthetic_log("GainNode.gain", clicks, np.tile([0.0, 0.5, 0.001, 0.0][:1], 100))
    assert code_checks(tempo_mapping, log) == []  # one value, 100 distinct times: fine for tempo
    few = synthetic_log("GainNode.gain", clicks[:5], np.zeros(5))
    assert "only 5 distinct time" in code_checks(tempo_mapping, few)[0]


def test_a_channel_that_names_its_node_is_checked_on_that_node_only(pitch_mapping, noaa):
    from dataclasses import replace

    ch = pitch_mapping.channels[0]
    t = pitch_mapping.time.sample_times(len(noaa))
    good = synthetic_log(ch.audio_param, t, expected_at(ch, noaa.values, pitch_mapping, t))
    other = [dict(e, node="N#2", value=e["value"] * 0 + 1.0) for e in good]  # a flat second node
    named = replace(pitch_mapping, channels=(replace(ch, node="N#1"),))
    note = automation_fidelity(named, noaa.values, good + other)[0]
    assert note.follows and "n=" in note.text
    wrong = replace(pitch_mapping, channels=(replace(ch, node="N#2"),))
    assert not automation_fidelity(wrong, noaa.values, good + other)[0].follows
    # a named node also lets a brightness channel be checked (otherwise only pitch and loudness are)
    bright = replace(ch, dimension="brightness", node="N#1")
    assert automation_fidelity(replace(pitch_mapping, channels=(bright,)), noaa.values, good)[
        0
    ].follows
