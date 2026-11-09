"""A one-sample click in the rendered audio must not decide the verdict.

On an Apple-silicon Mac the rendered `co2_fm_ok` audio held a 2-sample spike of amplitude about 2.1
that lifted four spectral-centroid frames and dropped the brightness correlation to 0.947. The
scorer now drops isolated outlier frames on the two relative dimensions (loudness, brightness).
Four tests use SYNTHETIC series (no audio, no browser); the last one renders a page and adds the
same click to the real audio, so it fails on Linux with the old scorer too.
"""

import dataclasses

import numpy as np
import pytest

from sonicheck.checker import check_rendering
from sonicheck.data import load_noaa_csv
from sonicheck.extract import Series
from sonicheck.render import render_page
from sonicheck.score import expected_at, score_channel

from .conftest import PAGES

STEP = 512 / 22050
T = np.arange(0, 60, STEP)
CLICK_HZ = (1000.0, 2900.0, 1800.0, 1200.0)  # the four frames seen on the Mac, in Hz


def series_from(x, t=T, name="x"):
    return Series(np.asarray(t), np.asarray(x, dtype=float), name, "")


def brightness_series(fm_mapping, noaa):
    ch = fm_mapping.channels[0]
    e = expected_at(ch, noaa.values, fm_mapping, T)
    return ch, 250 + 300 * np.sqrt(e)  # concave synthetic response, a few hundred Hz


def with_click(x, frames=CLICK_HZ, at=None):
    x = np.array(x, dtype=float)
    i = len(x) // 2 if at is None else at
    x[i : i + len(frames)] = frames
    return x


def check(rep, name):
    return next((c for c in rep.checks if c.name == name), None)


def test_isolated_outlier_frames_do_not_fail_a_correct_brightness_channel(fm_mapping, noaa):
    ch, x = brightness_series(fm_mapping, noaa)
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(with_click(x)))
    assert rep.passed, (rep.failures, [(c.name, c.value) for c in rep.checks])
    assert rep.primary_reason is None


def test_dropped_frames_are_reported_in_a_check(fm_mapping, noaa):
    ch, x = brightness_series(fm_mapping, noaa)
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(with_click(x)))
    c = check(rep, "outlier_frames_dropped")
    assert c is not None and c.passed
    assert 3 <= c.value <= 6  # 4 click frames plus up to 2 dilated neighbours
    clean = score_channel(ch, fm_mapping, noaa.values, series_from(x))
    c0 = check(clean, "outlier_frames_dropped")
    assert c0 is not None and c0.value == 0


def test_click_mask_is_dilated_by_one_frame_each_side():
    from sonicheck.score import drop_isolated_outliers

    x = np.linspace(400.0, 500.0, 600)  # 6 dropped frames stay under the 2 % share cap
    k = 300
    x[k : k + 4] = 4000.0
    mask = drop_isolated_outliers(x)
    assert mask[k - 1 : k + 5].all()  # k-1 .. k+4 inclusive: 4 click frames plus 1 each side
    assert int(mask.sum()) == 6


def test_many_outlier_frames_are_not_dropped_and_still_fail(fm_mapping, noaa, rng):
    ch, x = brightness_series(fm_mapping, noaa)
    bad = np.array(x)
    pos = rng.choice(len(bad), size=len(bad) // 10, replace=False)
    bad[pos] = rng.uniform(900, 3000, size=pos.size)
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(bad))
    assert not rep.passed
    c = check(rep, "outlier_frames_dropped")
    assert c is not None and c.value == 0  # a noisy measurement is scored as measured


def test_loudness_channel_ignores_isolated_outlier_frames(fm_mapping, noaa):
    ch = next(c for c in fm_mapping.channels if c.dimension == "loudness")
    e = expected_at(ch, noaa.values, fm_mapping, T)
    k = 0.35  # synthetic RMS per unit gain; calibration "scale" frees it
    x = k * e
    peak = float(x.max())
    bad = with_click(x, frames=[peak * f for f in (4, 8, 6, 5)])
    rep = score_channel(ch, fm_mapping, noaa.values, series_from(bad))
    assert rep.passed, (rep.failures, [(c.name, c.value) for c in rep.checks])
    assert 3 <= check(rep, "outlier_frames_dropped").value <= 6


@pytest.fixture(scope="module")
def fm_render():
    return render_page(PAGES / "co2_fm_ok.html")


@pytest.mark.browser
def test_click_in_rendered_fm_page_does_not_change_the_verdict(fm_render):
    a = fm_render.audio.copy()
    i = int(50.3 * fm_render.sample_rate)
    a[i] += 2.1
    a[i + 1] -= 2.1
    clicked = dataclasses.replace(fm_render, audio=a)
    data = load_noaa_csv(column=fm_render.mapping.dataset_column)
    rep = check_rendering(clicked, data, page_name="co2_fm_ok_click")
    got = {c.dimension: (c.passed, c.primary_reason) for c in rep.channels}
    assert all(p for p, _ in got.values()), got
