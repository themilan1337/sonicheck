from pathlib import Path

import numpy as np
import pytest

from sonicheck.data import load_noaa_csv
from sonicheck.mapping import read_mapping

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "pages"


def pytest_configure(config):
    config.addinivalue_line("markers", "browser: needs headless Chromium through Playwright")


@pytest.fixture(scope="session")
def noaa():
    return load_noaa_csv()


@pytest.fixture(scope="session")
def pitch_mapping():
    return read_mapping((PAGES / "co2_pitch_ok.html").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def fm_mapping():
    return read_mapping((PAGES / "co2_fm_ok.html").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def tempo_mapping():
    return read_mapping((PAGES / "co2_tempo_ok.html").read_text(encoding="utf-8"))


@pytest.fixture
def rng():
    return np.random.default_rng(7)
