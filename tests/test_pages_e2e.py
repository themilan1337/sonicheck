"""End to end: render every page, check it, and require the right verdict and the right reason."""

import subprocess
import sys

import pytest

from sonicheck.checker import check_page
from sonicheck.expected_outcomes import EXPECTED

from .conftest import PAGES, ROOT

pytestmark = pytest.mark.browser


def test_pages_are_up_to_date_with_their_generator():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_pages.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout


def test_every_page_has_an_expected_outcome():
    assert {p.stem for p in PAGES.glob("*.html")} == set(EXPECTED)


@pytest.fixture(scope="module")
def reports():
    cache = {}

    def get(stem):
        if stem not in cache:
            cache[stem] = check_page(PAGES / f"{stem}.html")[0]
        return cache[stem]

    return get


@pytest.mark.parametrize("stem", sorted(EXPECTED))
def test_page_gets_the_expected_verdict_and_reason(reports, stem):
    rep = reports(stem)
    got = {c.dimension: c.primary_reason for c in rep.channels}
    assert got == EXPECTED[stem]
    assert rep.passed == all(v is None for v in EXPECTED[stem].values())


def test_correct_pages_have_no_code_warnings(reports):
    for stem in ("co2_pitch_ok", "co2_fm_ok", "co2_tempo_ok"):
        assert reports(stem).code_warnings == []


def test_wrong_mapping_is_explained_and_flagged_in_the_code(reports):
    rep = reports("co2_pitch_BROKEN_wrong_mapping")
    ch = rep.channels[0]
    assert any("loudness follows the data" in d for d in ch.diagnosis)
    assert any("OscillatorNode.frequency" in w for w in rep.code_warnings)


def test_constant_index_page_keeps_its_good_channel(reports):
    rep = reports("co2_fm_BROKEN_index_constant")
    by = {c.dimension: c for c in rep.channels}
    assert by["loudness"].passed and not by["brightness"].passed
    # rank correlation alone would have passed the broken brightness channel
    sp = next(c for c in by["brightness"].checks if c.name == "spearman_signed")
    assert sp.passed


def test_time_faults_report_the_delay(reports):
    off = reports("co2_pitch_BROKEN_time_offset").channels[0]
    assert off.lag_s == pytest.approx(3.0, abs=0.1)
    drift = reports("co2_pitch_BROKEN_time_stretch").channels[0]
    assert drift.segment_lags_s[-1] - drift.segment_lags_s[0] > 1.5


def test_clipped_page_flags_the_late_record(reports):
    ch = reports("co2_pitch_BROKEN_clipped").channels[0]
    assert max(w.audio_end_s for w in ch.drift_windows) > 55
