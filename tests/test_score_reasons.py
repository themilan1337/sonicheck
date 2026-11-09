"""Reasons that earlier tests did not pin: polarity sign, LARGE_ERROR, NOT_MONOTONE, WEAK_TRACKING.

All cases are SYNTHETIC series built from the declared pitch mapping (no audio, no browser).
The constants below were chosen by running each case until it hit exactly its reason.
"""

from dataclasses import replace

import numpy as np

from sonicheck.extract import Series
from sonicheck.score import expected_at, score_channel

STEP = 512 / 22050
T = np.arange(0, 60, STEP)


def series_from(x, t=T, name="x"):
    return Series(np.asarray(t), np.asarray(x, dtype=float), name, "")


def exp(ch, m, noaa, t):
    return expected_at(ch, noaa.values, m, t)


def score(m, noaa, x, ch=None):
    ch = ch or m.channels[0]
    return score_channel(ch, m, noaa.values, series_from(x))


def test_correct_negative_polarity_channel_passes(pitch_mapping, noaa):
    # Kills the mutation that removes `* ch.polarity_sign`: without it a correct negative-polarity
    # channel is reported as REVERSED.
    ch = replace(pitch_mapping.channels[0], polarity="negative")
    rep = score(pitch_mapping, noaa, exp(ch, pitch_mapping, noaa, T), ch)
    assert rep.passed, rep.failures
    assert rep.primary_reason is None


def test_constant_offset_is_large_error(pitch_mapping, noaa):
    # A constant offset keeps the rank order; only the size of the error (nrmse) is too large.
    # Offsets of 0.04 to 0.2 octave were tried first (plan: 0.12 to 0.3) and fire TIME_DRIFT, 0.3
    # fires TIME_OFFSET, because the delay fit absorbs a small level shift; 0.5 octave is the
    # smallest tried that leaves LARGE_ERROR as the only failure (run of 18 Oct, Linux).
    # Kills the mutation that disables the LARGE_ERROR branch.
    ch = pitch_mapping.channels[0]
    rep = score(pitch_mapping, noaa, exp(ch, pitch_mapping, noaa, T) * 2**0.5)
    assert rep.failures == ["LARGE_ERROR"], rep.failures
    assert rep.primary_reason == "LARGE_ERROR"


def test_slow_wobble_in_the_trend_is_not_monotone(pitch_mapping, noaa):
    # Slow wobble of 0.03 octave with a period of about 3.4 s of audio (about 4 data years).
    ch = pitch_mapping.channels[0]
    wobble = 2 ** (0.03 * np.sin(2 * np.pi * T / 3.4))
    rep = score(pitch_mapping, noaa, exp(ch, pitch_mapping, noaa, T) * wobble)
    assert rep.primary_reason == "NOT_MONOTONE", (rep.failures, rep.primary_reason)


def test_noisy_but_unbiased_pitch_is_weak_tracking(pitch_mapping, noaa, rng):
    # Unbiased log-normal noise of 0.25 octave: correlation drops, no reversal, no saturation.
    ch = pitch_mapping.channels[0]
    x = exp(ch, pitch_mapping, noaa, T) * 2 ** rng.normal(0, 0.25, len(T))
    rep = score(pitch_mapping, noaa, x)
    assert rep.primary_reason == "WEAK_TRACKING", (rep.failures, rep.primary_reason)
