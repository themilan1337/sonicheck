"""Browser launch handling with a fake Playwright object (no browser, no network)."""

import pytest
from playwright.sync_api import Error as PlaywrightError

from sonicheck import render
from sonicheck.render import RenderError

MISSING = (
    "BrowserType.launch: Executable doesn't exist at /x/chrome\nPlease run: playwright install"
)


class FakeChromium:
    def __init__(self, first_error=None):
        self.first_error = first_error
        self.calls = []

    def launch(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1 and self.first_error is not None:
            raise self.first_error
        return "browser"


class FakeP:
    def __init__(self, first_error=None):
        self.chromium = FakeChromium(first_error)


def test_missing_browser_gives_install_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path))
    assert render._chromium_executable() is None
    with pytest.raises(RenderError) as exc:
        render._launch(FakeP(PlaywrightError(MISSING)))
    assert "uv run playwright install chromium" in str(exc.value)


def test_explicit_fallback_used_when_default_launch_fails(tmp_path, monkeypatch):
    exe = tmp_path / "chromium_headless_shell-1" / "chrome-linux" / "headless_shell"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path))
    p = FakeP(PlaywrightError(MISSING))
    assert render._launch(p) == "browser"
    assert p.chromium.calls == [{}, {"executable_path": str(exe)}]


def test_other_playwright_errors_are_not_hidden(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path))
    err = PlaywrightError("Target page, context or browser has been closed")
    with pytest.raises(PlaywrightError) as exc:
        render._launch(FakeP(err))
    assert exc.value is err
