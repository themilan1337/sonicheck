"""Write the test pages in pages/ from one template.

The pages imitate what a workshop LLM produces for a prompt like Chafe's published one
(standalone HTML + JavaScript, Web Audio, data downloaded from NOAA, start button, responsive
graph). They are test pages written for this repository in that style. No LLM API was called and
no workshop LLM produced them.

Each page has a machine-readable mapping block. The broken variants keep the block of the
correct page (the claim) and change the code (what the page does), one bug each.

Run:  uv run python scripts/make_pages.py          (rewrites pages/*.html)
      uv run python scripts/make_pages.py --check  (exit 1 if a file would change)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PAGES = Path(__file__).resolve().parents[1] / "pages"

DATA_URL = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv"
DURATION = 60.0
START, END = 1.0, 59.0
DATA_RANGE = [310, 435]

NOTICE = (
    "Test page for the sonification checker, written for this repository in the style of a page "
    "an LLM produces in a sonification workshop. It is not output of a "
    "workshop LLM and no LLM API was called. Data: NOAA GML Mauna Loa monthly mean CO2."
)


def mapping_block(page: str, channels: list[dict]) -> str:
    block = {
        "schema": "sonification-mapping/1",
        "page": page,
        "dataset": {"url": DATA_URL, "column": "average", "unit": "ppm"},
        "time": {
            "duration_s": DURATION,
            "audio_start_s": START,
            "audio_end_s": END,
            "map": "index-linear",
        },
        "render": {"sample_rate": 48000, "start_selector": "#start"},
        "channels": channels,
    }
    return json.dumps(block, indent=2)


def ch_pitch(scale="log", polarity="positive"):
    return {
        "id": "co2-pitch",
        "dimension": "pitch",
        "audio_param": "OscillatorNode.frequency",
        "data_range": DATA_RANGE,
        "output_range": [220, 880],
        "unit": "Hz",
        "scale": scale,
        "polarity": polarity,
    }


def ch_index():
    return {
        "id": "co2-fm-index",
        "dimension": "brightness",
        "audio_param": "GainNode.gain",
        "data_range": DATA_RANGE,
        "output_range": [0.5, 6.0],
        "unit": "FM modulation index",
        "scale": "linear",
        "polarity": "positive",
    }


def ch_amp():
    return {
        "id": "co2-amplitude",
        "dimension": "loudness",
        "audio_param": "GainNode.gain",
        "data_range": DATA_RANGE,
        "output_range": [0.1, 0.4],
        "unit": "gain",
        "scale": "linear",
        "polarity": "positive",
    }


def ch_tempo(polarity="positive"):
    return {
        "id": "co2-tempo",
        "dimension": "tempo",
        "audio_param": "GainNode.gain",
        "data_range": DATA_RANGE,
        "output_range": [2, 10],
        "unit": "clicks per second",
        "scale": "linear",
        "polarity": polarity,
    }


COMMON_JS = r"""
(function () {
  'use strict';
  const MAPPING = JSON.parse(document.getElementById('sonification-mapping').textContent);
  const TIME = MAPPING.time;
  const DATA_URL = MAPPING.dataset.url;
  const COLUMN = __COLUMN__;
  const startBtn = document.getElementById('start');
  const statusEl = document.getElementById('status');
  const canvas = document.getElementById('chart');
  const g = canvas.getContext('2d');
  let values = [];
  let ctx = null;
  let playing = false;

  async function loadData() {
    statusEl.textContent = 'Downloading data from NOAA...';
    const res = await fetch(DATA_URL);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const text = await res.text();
    let col = -1;
    values = [];
    for (const raw of text.split('\n')) {
      const line = raw.trim();
      if (!line || line.startsWith('#')) continue;
      const cells = line.split(',');
      if (col < 0) { col = cells.indexOf(COLUMN); continue; }   // header row
      const v = parseFloat(cells[col]);
      if (v > 0) values.push(v);                                // -99.99 marks missing
    }
    statusEl.textContent = 'Loaded ' + values.length + ' monthly values';
    drawChart(0);
  }

  function clamp01(x) { return Math.max(0, Math.min(1, x)); }

  function drawChart(progress) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#fff'; g.fillRect(0, 0, w, h);
    if (!values.length) return;
    const lo = Math.min(...values), hi = Math.max(...values), pad = 36;
    g.strokeStyle = '#1a4f8b'; g.lineWidth = 2; g.beginPath();
    values.forEach((v, i) => {
      const x = pad + (i / (values.length - 1)) * (w - 2 * pad);
      const y = h - pad - ((v - lo) / (hi - lo)) * (h - 2 * pad);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    });
    g.stroke();
    g.fillStyle = '#222'; g.font = '12px sans-serif';
    g.fillText(Math.round(hi) + ' ppm', 4, pad); g.fillText(Math.round(lo) + ' ppm', 4, h - pad);
    g.fillStyle = '#c0392b';
    g.fillRect(pad + progress * (w - 2 * pad) - 1, pad, 2, h - 2 * pad);
  }

__SCHEDULE__

  function animate() {
    if (!playing || !ctx) return;
    const t = ctx.currentTime;
    drawChart(clamp01((t - TIME.audio_start_s) / (TIME.audio_end_s - TIME.audio_start_s)));
    requestAnimationFrame(animate);
  }

  function stop() {
    playing = false;
    startBtn.textContent = 'Start';
    statusEl.textContent = 'Stopped';
    if (ctx && ctx.close) { try { ctx.close(); } catch (e) { /* offline contexts */ } }
    ctx = null;
    drawChart(0);
  }

  async function start() {
    if (playing) { stop(); return; }
    try {
      if (!values.length) await loadData();
      ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: MAPPING.render.sample_rate });
      schedule(ctx);
      if (ctx.resume) ctx.resume();
      playing = true;
      startBtn.textContent = 'Stop';
      statusEl.textContent = 'Playing';
      animate();
      setTimeout(() => { if (playing) stop(); }, TIME.duration_s * 1000);
    } catch (e) {
      statusEl.textContent = 'Error: ' + e.message;
    }
  }

  startBtn.addEventListener('click', start);
  window.addEventListener('resize', () => drawChart(0));
  loadData().catch(e => { statusEl.textContent = 'Error loading data: ' + e.message; });
})();
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<!-- __NOTICE__ -->
<style>
  :root { color-scheme: light; }
  body { font-family: system-ui, sans-serif; margin: 0; padding: 16px; background: #fafafa; color: #222; }
  main { max-width: 760px; margin: 0 auto; }
  h1 { font-size: 1.3rem; }
  button { font-size: 1rem; padding: 10px 18px; min-height: 44px; border: 2px solid #1a4f8b;
           background: #1a4f8b; color: #fff; border-radius: 6px; cursor: pointer; }
  button:focus-visible { outline: 3px solid #f5a623; outline-offset: 2px; }
  #chart { width: 100%; height: 260px; border: 1px solid #bbb; background: #fff; margin-top: 12px; }
  #status { margin-left: 12px; }
</style>
</head>
<body>
<main>
  <h1>__TITLE__</h1>
  <p>__DESCRIPTION__</p>
  <button id="start" type="button">Start</button>
  <span id="status" role="status" aria-live="polite">Loading data...</span>
  <canvas id="chart" role="img" aria-label="Line graph of monthly mean CO2 at Mauna Loa, 1958 to 2026"></canvas>
</main>
<script type="application/json" id="sonification-mapping">
__MAPPING__
</script>
<script>__JS__</script>
</body>
</html>
"""

# ---- schedule() bodies ----------------------------------------------------------------------

# Time of sample i. The bug variants change this or the normalisation.
T_OK = "TIME.audio_start_s + (TIME.audio_end_s - TIME.audio_start_s) * i / (values.length - 1)"


def pitch_schedule(
    norm="clamp01((v - DLO) / (DHI - DLO))",
    freq="FLO * Math.pow(FHI / FLO, n)",
    ramp="exponentialRampToValueAtTime",
    time=T_OK,
    constant_pitch=False,
    gain_follows_data=False,
    note="",
):
    set0 = "440" if constant_pitch else "toFrequency(values[0])"
    target = "440" if constant_pitch else "toFrequency(v)"
    ramp_freq = f"osc.frequency.{ramp}({target}, tAt(i));"
    gain_lines = ""
    if gain_follows_data:
        gain_lines = (
            "\n    amp.gain.setValueAtTime(0.05, 0);"
            "\n    values.forEach((v, i) => amp.gain.exponentialRampToValueAtTime("
            "0.05 + 0.3 * clamp01((v - DLO) / (DHI - DLO)), tAt(i)));"
        )
    return f"""
  const CH = MAPPING.channels[0];
  const [DLO, DHI] = CH.data_range;      // CO2 range in ppm
  const [FLO, FHI] = CH.output_range;    // frequency range in Hz
  {note}
  function toFrequency(v) {{
    const n = {norm};
    return {freq};
  }}
  function tAt(i) {{ return {time}; }}

  function schedule(ctx) {{
    const osc = ctx.createOscillator();
    const amp = ctx.createGain();
    osc.type = 'triangle';
    amp.gain.value = 0.3;
    osc.connect(amp);
    amp.connect(ctx.destination);
    osc.frequency.setValueAtTime({set0}, 0);
    values.forEach((v, i) => {{
      {ramp_freq}
    }});{gain_lines}
    osc.start(0);
    osc.stop(TIME.duration_s);
  }}
"""


FM_SCHEDULE = """
  const IDX = MAPPING.channels[0];       // modulation index channel
  const AMP = MAPPING.channels[1];       // amplitude channel
  const [DLO, DHI] = IDX.data_range;
  const [ILO, IHI] = IDX.output_range;
  const [ALO, AHI] = AMP.output_range;
  const CARRIER_HZ = 220, MOD_HZ = 220;  // 1:1 ratio keeps the spectrum harmonic
  function tAt(i) { return TIME.audio_start_s + (TIME.audio_end_s - TIME.audio_start_s) * i / (values.length - 1); }

  function schedule(ctx) {
    const carrier = ctx.createOscillator();
    const modulator = ctx.createOscillator();
    const modDepth = ctx.createGain();   // gain = index * modulator frequency (Hz of deviation)
    const master = ctx.createGain();
    carrier.frequency.value = CARRIER_HZ;
    modulator.frequency.value = MOD_HZ;
    modulator.connect(modDepth);
    modDepth.connect(carrier.frequency);
    carrier.connect(master);
    master.connect(ctx.destination);
    const first = clamp01((values[0] - DLO) / (DHI - DLO));
    modDepth.gain.setValueAtTime((ILO + first * (IHI - ILO)) * MOD_HZ, 0);
    master.gain.setValueAtTime(ALO + first * (AHI - ALO), 0);
    values.forEach((v, i) => {
      const n = clamp01((v - DLO) / (DHI - DLO));
      const nIdx = __NORM_FM__;
      modDepth.gain.__IDX_RAMP__((ILO + nIdx * (IHI - ILO)) * MOD_HZ, tAt(i));
      master.gain.exponentialRampToValueAtTime(ALO + n * (AHI - ALO), tAt(i));
    });
    carrier.start(0); modulator.start(0);
    carrier.stop(TIME.duration_s); modulator.stop(TIME.duration_s);
  }
"""

TEMPO_SCHEDULE = """
  const CH = MAPPING.channels[0];
  const [DLO, DHI] = CH.data_range;
  const [RLO, RHI] = CH.output_range;    // clicks per second
  function tAt(i) { return TIME.audio_start_s + (TIME.audio_end_s - TIME.audio_start_s) * i / (values.length - 1); }
  function valueAt(t) {                  // linear interpolation of the series at audio time t
    const x = (t - TIME.audio_start_s) / (TIME.audio_end_s - TIME.audio_start_s) * (values.length - 1);
    const i = Math.max(0, Math.min(values.length - 1, x));
    const i0 = Math.floor(i), i1 = Math.min(values.length - 1, i0 + 1);
    return values[i0] + (values[i1] - values[i0]) * (i - i0);
  }
  function clicksPerSecond(v) {
    let n = clamp01((v - DLO) / (DHI - DLO));
    __TEMPO_POLARITY__
    return RLO + n * (RHI - RLO);
  }

  function schedule(ctx) {
    const osc = ctx.createOscillator();
    const env = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = 1000;
    env.gain.value = 0;
    osc.connect(env);
    env.connect(ctx.destination);
    // One short click per step; the gap to the next click is 1 / rate at the click time.
    let t = TIME.audio_start_s;
    while (t <= TIME.audio_end_s) {
      env.gain.setValueAtTime(0, t);
      env.gain.linearRampToValueAtTime(0.5, t + 0.002);
      env.gain.exponentialRampToValueAtTime(0.001, t + 0.03);
      t += 1 / clicksPerSecond(valueAt(t));
    }
    osc.start(0);
    osc.stop(TIME.duration_s);
  }
"""


def build(
    name,
    title,
    desc,
    channels,
    schedule,
    column="'average'",
):
    js = COMMON_JS.replace("__SCHEDULE__", schedule).replace("__COLUMN__", column)
    html = (
        PAGE.replace("__TITLE__", title)
        .replace("__NOTICE__", NOTICE)
        .replace("__DESCRIPTION__", desc)
        .replace("__MAPPING__", mapping_block(name, channels))
        .replace("__JS__", js)
    )
    return html


def fm_schedule(idx_ramp="exponentialRampToValueAtTime", norm_fm="n"):
    return FM_SCHEDULE.replace("__IDX_RAMP__", idx_ramp).replace("__NORM_FM__", norm_fm)


def all_pages() -> dict[str, str]:
    pitch_desc = (
        "CO2 at Mauna Loa mapped to pitch: 310 to 435 ppm becomes 220 to 880 Hz "
        "(two octaves, equal steps in octaves)."
    )
    p: dict[str, str] = {}
    p["co2_pitch_ok.html"] = build(
        "co2_pitch_ok", "Mauna Loa CO2 as pitch", pitch_desc, [ch_pitch()], pitch_schedule()
    )
    p["co2_pitch_BROKEN_wrong_mapping.html"] = build(
        "co2_pitch_BROKEN_wrong_mapping",
        "Mauna Loa CO2 as pitch",
        pitch_desc,
        [ch_pitch()],
        pitch_schedule(
            constant_pitch=True,
            gain_follows_data=True,
            note="// BUG: data drives the output gain; the oscillator frequency stays at 440 Hz",
        ),
    )
    p["co2_pitch_BROKEN_reversed.html"] = build(
        "co2_pitch_BROKEN_reversed",
        "Mauna Loa CO2 as pitch",
        pitch_desc,
        [ch_pitch()],
        pitch_schedule(
            norm="1 - clamp01((v - DLO) / (DHI - DLO))",
            note="// BUG: the normalisation is inverted, so higher CO2 gives lower pitch",
        ),
    )
    p["co2_pitch_BROKEN_clipped.html"] = build(
        "co2_pitch_BROKEN_clipped",
        "Mauna Loa CO2 as pitch",
        pitch_desc,
        [ch_pitch()],
        pitch_schedule(
            norm="clamp01((v - DLO) / (390 - DLO))",
            note="// BUG: 390 ppm is hard-coded as the top of the range, so later years saturate",
        ),
    )
    p["co2_pitch_BROKEN_time_offset.html"] = build(
        "co2_pitch_BROKEN_time_offset",
        "Mauna Loa CO2 as pitch",
        pitch_desc,
        [ch_pitch()],
        pitch_schedule(
            time="LEAD_IN + " + T_OK,
            note="// BUG: a 3 s lead-in was added to the schedule but not to the declared time map\n"
            "  const LEAD_IN = 3.0;",
        ),
    )
    p["co2_pitch_BROKEN_time_stretch.html"] = build(
        "co2_pitch_BROKEN_time_stretch",
        "Mauna Loa CO2 as pitch",
        pitch_desc,
        [ch_pitch()],
        pitch_schedule(
            time="TIME.audio_start_s + STEP * i",
            note="// BUG: fixed 74.5 ms per month instead of (end - start) / (n - 1), so the\n"
            "  // sound runs about 5.6 percent slower than declared and drifts later and later\n"
            "  const STEP = 0.0745;",
        ),
    )
    p["co2_pitch_BROKEN_scale_linear_hz.html"] = build(
        "co2_pitch_BROKEN_scale_linear_hz",
        "Mauna Loa CO2 as pitch",
        pitch_desc,
        [ch_pitch()],
        pitch_schedule(
            freq="FLO + n * (FHI - FLO)",
            ramp="linearRampToValueAtTime",
            note="// BUG (subtle): linear steps in Hz, while the declared scale is log (octaves)",
        ),
    )
    p["co2_pitch_BROKEN_wrong_column.html"] = build(
        "co2_pitch_BROKEN_wrong_column",
        "Mauna Loa CO2 as pitch",
        pitch_desc,
        [ch_pitch()],
        pitch_schedule(
            note="// BUG (subtle): the page reads the deseasonalized column, not the monthly mean"
        ),
        column="'deseasonalized'",
    )
    fm_desc = (
        "CO2 at Mauna Loa mapped to an FM tone: the modulation index (brightness) rises from "
        "0.5 to 6 and the amplitude from 0.1 to 0.4 as CO2 goes from 310 to 435 ppm."
    )
    fm_channels = [ch_index(), ch_amp()]
    p["co2_fm_ok.html"] = build(
        "co2_fm_ok", "Mauna Loa CO2 as FM tone", fm_desc, fm_channels, fm_schedule()
    )
    p["co2_fm_BROKEN_index_constant.html"] = build(
        "co2_fm_BROKEN_index_constant",
        "Mauna Loa CO2 as FM tone",
        fm_desc,
        fm_channels,
        fm_schedule(norm_fm="0.5   /* BUG: modulation index fixed, only the amplitude follows */"),
    )
    tempo_desc = (
        "CO2 at Mauna Loa mapped to tempo: a click train speeds up from 2 to 10 clicks per "
        "second as CO2 goes from 310 to 435 ppm."
    )
    p["co2_tempo_ok.html"] = build(
        "co2_tempo_ok",
        "Mauna Loa CO2 as tempo",
        tempo_desc,
        [ch_tempo()],
        TEMPO_SCHEDULE.replace("__TEMPO_POLARITY__", ""),
    )
    p["co2_tempo_BROKEN_reversed.html"] = build(
        "co2_tempo_BROKEN_reversed",
        "Mauna Loa CO2 as tempo",
        tempo_desc,
        [ch_tempo()],
        TEMPO_SCHEDULE.replace(
            "__TEMPO_POLARITY__", "n = 1 - n;   // BUG: higher CO2 slows the clicks down"
        ),
    )
    return p


def main() -> int:
    check = "--check" in sys.argv
    PAGES.mkdir(exist_ok=True)
    changed = 0
    for fname, html in all_pages().items():
        path = PAGES / fname
        old = path.read_text(encoding="utf-8") if path.exists() else None
        if old != html:
            changed += 1
            if not check:
                path.write_text(html, encoding="utf-8")
            print(("would change " if check else "wrote ") + fname)
    return 1 if (check and changed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
