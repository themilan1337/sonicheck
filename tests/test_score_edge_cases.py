"""No silent passes: a check that was not evaluated is null, and a measurement that cannot be
judged is LOW_COVERAGE, not a verdict about the page. All offline, synthetic series."""

import json
from dataclasses import replace

import numpy as np
import pytest

from sonicheck import score
from sonicheck.extract import Series
from sonicheck.score import expected_at, score_channel

STEP = 512 / 22050
T = np.arange(0, 60, STEP)


def series_from(x, t=T, name="x"):
    return Series(np.asarray(t), np.asarray(x, dtype=float), name, "")


def check(rep, name):
    return next(c for c in rep.checks if c.name == name)


def test_nan_trend_gives_a_named_failure_not_a_silent_pass(pitch_mapping, noaa, monkeypatch):
    # No natural input reaches this branch, so the trend helper is forced to return NaN.
    monkeypatch.setattr(score, "_trend_and_detail", lambda *a, **k: (float("nan"), 0.95))
    ch = pitch_mapping.channels[0]
    x = expected_at(ch, noaa.values, pitch_mapping, T)
    rep = score_channel(ch, pitch_mapping, noaa.values, series_from(x))
    assert rep.passed is False
    assert rep.primary_reason == "LOW_COVERAGE"


@pytest.mark.parametrize("n", [10, 20])
def test_short_data_record_is_not_blamed_on_the_page(pitch_mapping, noaa, n):
    short = noaa.values[:n]
    ch = pitch_mapping.channels[0]
    x = expected_at(ch, short, pitch_mapping, T)
    rep = score_channel(ch, pitch_mapping, short, series_from(x))
    assert rep.primary_reason == "LOW_COVERAGE"


def test_not_evaluated_checks_are_null_not_passed(pitch_mapping, tempo_mapping, noaa):
    ch = pitch_mapping.channels[0]
    flipped = replace(ch, polarity="negative")
    x = expected_at(flipped, noaa.values, pitch_mapping, T)
    rep = score_channel(ch, pitch_mapping, noaa.values, series_from(x))
    assert rep.primary_reason == "REVERSED"
    for name in ("lag_s", "lag_range_s"):
        c = check(rep, name)
        assert c.value is None and c.passed is None, (name, c)

    from .test_score import onset_series

    tch = tempo_mapping.channels[0]
    trep = score_channel(tch, tempo_mapping, noaa.values, onset_series(tempo_mapping, noaa, tch))
    for name in ("trend_agreement", "detail_corr"):
        c = check(trep, name)
        assert c.value is None and c.passed is None, (name, c)


def test_report_json_keeps_null_for_not_evaluated(pitch_mapping, noaa):
    from sonicheck.checker import _clean

    ch = pitch_mapping.channels[0]
    flipped = replace(ch, polarity="negative")
    x = expected_at(flipped, noaa.values, pitch_mapping, T)
    rep = score_channel(ch, pitch_mapping, noaa.values, series_from(x))
    d = json.loads(json.dumps(_clean(rep.to_dict()), allow_nan=False))
    lag = next(c for c in d["checks"] if c["name"] == "lag_s")
    assert lag["value"] is None and lag["passed"] is None
