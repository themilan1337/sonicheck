"""Rendering in headless Chromium (Playwright). Needs /opt/pw-browsers or a Playwright install."""

import numpy as np
import pytest

from sonicheck.render import RenderError, render_page

from .conftest import PAGES

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def ok_render():
    return render_page(PAGES / "co2_pitch_ok.html")


def test_render_has_declared_length_rate_and_headroom(ok_render):
    assert ok_render.sample_rate == 48000
    assert len(ok_render.audio) == 60 * 48000
    assert 0.25 < ok_render.peak < 0.35  # the page sets a gain of 0.3 on a unit-amplitude wave
    assert np.isfinite(ok_render.audio).all()
    assert ok_render.console == []


def test_render_is_deterministic(ok_render):
    again = render_page(PAGES / "co2_pitch_ok.html")
    assert again.sha256 == ok_render.sha256
    assert np.array_equal(again.audio, ok_render.audio)


def test_automation_log_shows_what_the_page_scheduled(ok_render):
    ev = [e for e in ok_render.automation if e["param"] == "OscillatorNode.frequency"]
    assert len(ev) == 824  # one setValueAtTime plus one ramp per monthly value
    assert {e["method"] for e in ev} == {"setValueAtTime", "exponentialRampToValueAtTime"}
    times = [e["time"] for e in ev[1:]]
    assert times[0] == pytest.approx(1.0) and times[-1] == pytest.approx(59.0)
    assert min(e["value"] for e in ev) > 220 and max(e["value"] for e in ev) < 880


def test_wrong_mapping_page_automates_gain_not_frequency():
    r = render_page(PAGES / "co2_pitch_BROKEN_wrong_mapping.html")
    freq_values = {
        round(e["value"], 3) for e in r.automation if e["param"] == "OscillatorNode.frequency"
    }
    gain_values = {round(e["value"], 4) for e in r.automation if e["param"] == "GainNode.gain"}
    assert freq_values == {440.0}
    assert len(gain_values) > 100


def test_page_without_audio_raises(tmp_path):
    html = (PAGES / "co2_pitch_ok.html").read_text(encoding="utf-8")
    html = html.replace("schedule(ctx);", "/* no audio */")
    p = tmp_path / "silent.html"
    p.write_text(html, encoding="utf-8")
    # the page still creates a context, so it renders silence rather than failing
    r = render_page(p)
    assert r.peak == 0.0
    # a page with no mapping block is rejected before any browser starts
    q = tmp_path / "nomapping.html"
    q.write_text("<html><body>no block</body></html>", encoding="utf-8")
    from sonicheck.mapping import MappingError

    with pytest.raises(MappingError):
        render_page(q)


def test_page_that_never_creates_a_context_is_an_error(tmp_path):
    html = (PAGES / "co2_pitch_ok.html").read_text(encoding="utf-8")
    html = html.replace(
        "ctx = new (window.AudioContext || window.webkitAudioContext)", "ctx = ({}) || ("
    )
    html = html.replace("{ sampleRate: MAPPING.render.sample_rate });", "0);")
    p = tmp_path / "noctx.html"
    p.write_text(html, encoding="utf-8")
    with pytest.raises((RenderError, Exception)):
        render_page(p, timeout_ms=4000)


def test_render_never_reaches_the_network(tmp_path):
    html = (PAGES / "co2_pitch_ok.html").read_text(encoding="utf-8")
    html = html.replace(
        "loadData().catch(",
        "fetch('https://example.org/x').then(()=>console.log('LEAK')).catch(()=>console.log('blocked'));\n"
        "  loadData().catch(",
    )
    p = tmp_path / "leak.html"
    p.write_text(html, encoding="utf-8")
    r = render_page(p)
    assert "log: LEAK" not in r.console


VIRTUAL_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>timer page (test)</title></head>
<body><button id="go">go</button><span id="status">Loaded</span>
<script type="application/json" id="sonification-mapping">
{"schema": "sonification-mapping/1",
 "dataset": {"url": "https://example.test/none.csv", "column": "average", "unit": "ppm"},
 "time": {"duration_s": 4.0, "audio_start_s": 0.1, "audio_end_s": 3.9, "map": "index-linear"},
 "render": {"sample_rate": 22050, "start_selector": "#go", "virtual_clock": __VIRTUAL__},
 "channels": [{"id": "p", "dimension": "pitch", "audio_param": "OscillatorNode.frequency",
   "data_range": [0, 1], "output_range": [220, 880], "unit": "Hz", "scale": "linear",
   "polarity": "positive"}]}
</script>
<script>
// SYNTHETIC test page: a page that updates its sound from setInterval and audioContext.currentTime,
// the pattern of live demos. Frequency = 220 + 100 * t.
document.getElementById('go').addEventListener('click', () => {
  const ctx = new AudioContext();
  const osc = ctx.createOscillator();
  osc.frequency.value = 220;
  osc.connect(ctx.destination);
  osc.start();
  setInterval(() => {
    osc.frequency.setValueAtTime(220 + 100 * ctx.currentTime, ctx.currentTime);
  }, 50);
});
</script></body></html>
"""


def test_virtual_clock_renders_a_timer_driven_page(tmp_path):
    from sonicheck.extract import extract_pitch, to_analysis_rate

    p = tmp_path / "timer.html"
    p.write_text(VIRTUAL_PAGE.replace("__VIRTUAL__", "true"), encoding="utf-8")
    r = render_page(p)
    s = extract_pitch(to_analysis_rate(r.audio, r.sample_rate), fmin=110, fmax=1760)
    for t0 in (1.0, 2.0, 3.0):
        near = s.x[(abs(s.t - t0) < 0.15) & s.valid]
        assert near.size > 3
        assert np.median(near) == pytest.approx(220 + 100 * t0, abs=15)
    # the same page rendered twice is identical
    assert render_page(p).sha256 == r.sha256


def test_timer_page_without_virtual_clock_is_reported_not_misrendered(tmp_path):
    p = tmp_path / "timer_nov.html"
    p.write_text(VIRTUAL_PAGE.replace("__VIRTUAL__", "false"), encoding="utf-8")
    with pytest.raises(RenderError, match="virtual_clock"):
        render_page(p, timeout_ms=5000)


LATE_TIMEOUT_PAGE = (
    VIRTUAL_PAGE.replace(
        '<span id="status">Loaded</span>',
        "<script>fetch('https://example.test/none.csv');</script>",
    )
    .replace(
        "}, 50);\n});",
        "}, 50);\n  // asked for mid-run: due 1.0 s after the audio time at which it is set (fires at 2.0 s)\n"
        "  setTimeout(() => setTimeout(() => { late = true; }, 1000), 1000);\n});",
    )
    .replace(
        "osc.frequency.setValueAtTime(220 + 100 * ctx.currentTime, ctx.currentTime);",
        "osc.frequency.setValueAtTime(late ? 800 : 220 + 100 * ctx.currentTime, ctx.currentTime);",
    )
    .replace("document.getElementById('go')", "let late = false;\ndocument.getElementById('go')", 1)
)


def test_virtual_clock_times_a_timeout_set_mid_run_from_the_audio_time_it_was_set(tmp_path):
    # also a page with no #status element (a real LLM page): the render must not wait for one
    from sonicheck.extract import extract_pitch, to_analysis_rate

    p = tmp_path / "late.html"
    p.write_text(LATE_TIMEOUT_PAGE.replace("__VIRTUAL__", "true"), encoding="utf-8")
    assert "setTimeout(() => setTimeout" in p.read_text(encoding="utf-8")
    r = render_page(p)
    s = extract_pitch(to_analysis_rate(r.audio, r.sample_rate), fmin=110, fmax=1760)
    for t0, want in ((1.0, 320), (1.8, 400), (2.5, 800), (3.5, 800)):
        near = s.x[(abs(s.t - t0) < 0.1) & s.valid]
        assert near.size > 2
        assert np.median(near) == pytest.approx(want, abs=25), (t0, np.median(near))
