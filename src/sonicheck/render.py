"""Render a sonification page to audio, offline and deterministically, in headless Chromium.

How it works
------------
1. The page is served from a fake https origin and every network request is answered by us:
   the page itself, and the dataset URL it declares (answered from the committed NOAA csv).
   Anything else is aborted, so a render never touches the network.
2. An init script runs before the page's own scripts. It replaces `AudioContext` by a subclass
   of `OfflineAudioContext` of the declared duration and sample rate, so the page's normal
   "create context, schedule parameter automation, start oscillators" code builds an offline
   graph. It also records every AudioParam automation call (node type, param, time, value).
3. The harness clicks the page's start button, waits until the page has stopped scheduling,
   calls `startRendering()` and brings the samples back as float32.

Limit: a page that updates its sound from `setInterval` or `requestAnimationFrame` using
`audioContext.currentTime` (as the live demo on Chafe's page does) schedules nothing up front;
offline, `currentTime` stays 0 until rendering. Such pages need `render.virtual_clock: true`
in their mapping: timers then run at audio time while the offline context is suspended.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import DEFAULT_CSV
from .mapping import Mapping, read_mapping, read_mapping_file

PAGE_ORIGIN = "https://sonicheck.test/"

INIT_JS = r"""
(() => {
  const CFG = __CFG__;
  const log = [];
  const owners = new WeakMap();
  const timers = [];
  window.__sonicheck = { log, ctx: null, timers, lastActivity: performance.now() };
  if (CFG.virtual_clock) {
    // Timers never fire by themselves; the driver runs them at audio times (see RENDER_VIRTUAL_JS).
    let nextId = 1;
    const add = (fn, ms, repeat) => {
      const id = nextId++;
      const d = Math.max(Number(ms) || 0, 1) / 1000;
      // due d seconds after the audio time at which the page asked (0 before the context exists)
      const now = window.__sonicheck.ctx ? window.__sonicheck.ctx.currentTime : 0;
      timers.push({ id, fn, ms: d * 1000, next: now + d, repeat, active: true });
      return id;
    };
    window.setInterval = (fn, ms) => add(fn, ms, true);
    window.setTimeout = (fn, ms) => add(fn, ms, false);
    window.clearInterval = window.clearTimeout = (id) => {
      for (const t of timers) if (t.id === id) t.active = false;
    };
  }

  const counts = {};
  const tag = (node) => {
    const cls = node.constructor.name;
    counts[cls] = (counts[cls] || 0) + 1;
    for (const k in node) {
      let v;
      try { v = node[k]; } catch (e) { continue; }
      if (v instanceof AudioParam) owners.set(v, { key: cls + '.' + k, node: cls + '#' + counts[cls] });
    }
    return node;
  };
  for (const name of Object.getOwnPropertyNames(BaseAudioContext.prototype)) {
    if (!name.startsWith('create')) continue;
    const orig = BaseAudioContext.prototype[name];
    if (typeof orig !== 'function') continue;
    BaseAudioContext.prototype[name] = function (...args) {
      const node = orig.apply(this, args);
      if (node && typeof node === 'object') tag(node);
      window.__sonicheck.lastActivity = performance.now();
      return node;
    };
  }
  for (const m of ['setValueAtTime', 'linearRampToValueAtTime', 'exponentialRampToValueAtTime',
                   'setTargetAtTime', 'setValueCurveAtTime']) {
    const orig = AudioParam.prototype[m];
    AudioParam.prototype[m] = function (...args) {
      const o = owners.get(this) || { key: 'unknown', node: 'unknown' };
      log.push({ param: o.key, node: o.node, method: m,
                 value: typeof args[0] === 'number' ? args[0] : null,
                 time: typeof args[1] === 'number' ? args[1] : null });
      window.__sonicheck.lastActivity = performance.now();
      return orig.apply(this, args);
    };
  }

  const REAL = {
    suspend: OfflineAudioContext.prototype.suspend,
    resume: OfflineAudioContext.prototype.resume,
  };
  window.__sonicheck.real = REAL;

  class ShimContext extends OfflineAudioContext {
    constructor() {
      super(1, Math.round(CFG.duration_s * CFG.sample_rate), CFG.sample_rate);
      window.__sonicheck.ctx = this;
    }
    resume() { return Promise.resolve(); }
    suspend() { return Promise.resolve(); }
    close() { return Promise.resolve(); }
  }
  window.AudioContext = ShimContext;
  window.webkitAudioContext = ShimContext;
})();
"""

RENDER_VIRTUAL_JS = r"""
async () => {
  const sc = window.__sonicheck;
  const ctx = sc.ctx;
  if (!ctx) return { error: 'page never created an AudioContext' };
  const dur = ctx.length / ctx.sampleRate;
  const due = () => {
    let best = null;
    for (const t of sc.timers) if (t.active && (best === null || t.next < best.next)) best = t;
    return best;
  };
  const arm = () => {
    const t = due();
    if (!t || t.next >= dur - 0.01) return null;
    return sc.real.suspend.call(ctx, t.next);
  };
  let p = arm();
  const rendering = ctx.startRendering();
  let calls = 0;
  while (p) {
    await p;
    const t = due();
    t.fn();
    calls += 1;
    if (t.repeat) t.next += t.ms / 1000; else t.active = false;
    p = arm();
    sc.real.resume.call(ctx);
  }
  const buf = await rendering;
  const data = buf.getChannelData(0);
  const blob = new Blob([data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)]);
  const url = await new Promise((res) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.readAsDataURL(blob);
  });
  return { sample_rate: buf.sampleRate, n: data.length, b64: url.split(',')[1], timer_calls: calls };
}
"""

RENDER_JS = r"""
async () => {
  const sc = window.__sonicheck;
  if (!sc.ctx) return { error: 'page never created an AudioContext' };
  const buf = await sc.ctx.startRendering();
  const data = buf.getChannelData(0);
  const blob = new Blob([data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)]);
  const url = await new Promise((res) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.readAsDataURL(blob);
  });
  return { sample_rate: buf.sampleRate, n: data.length, b64: url.split(',')[1] };
}
"""


@dataclass
class Rendering:
    audio: np.ndarray
    sample_rate: int
    automation: list[dict]
    mapping: Mapping
    console: list[str] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.audio.astype("<f4").tobytes()).hexdigest()

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.audio))) if self.audio.size else 0.0


class RenderError(RuntimeError):
    pass


def _chromium_executable() -> str | None:
    """Explicit path under /opt/pw-browsers when the pinned Playwright cannot find its build."""
    base = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/opt/pw-browsers"))
    for pat in (
        "chromium_headless_shell-*/chrome-linux/headless_shell",
        "chromium-*/chrome-linux/chrome",
    ):
        hits = sorted(base.glob(pat))
        if hits:
            return str(hits[-1])
    return None


INSTALL_HINT = (
    "Chromium for Playwright is not installed. On your own machine run "
    "`uv run playwright install chromium` once, then repeat the command. "
    "/opt/pw-browsers is only the build sandbox's browser folder."
)


def _launch(p):
    """Launch headless Chromium; fall back to an explicit build under PLAYWRIGHT_BROWSERS_PATH.

    A missing browser raises RenderError with the install command; any other Playwright error
    is re-raised unchanged."""
    from playwright.sync_api import Error as PlaywrightError

    try:
        return p.chromium.launch()
    except PlaywrightError as err:
        exe = _chromium_executable()
        if exe is not None:
            return p.chromium.launch(executable_path=exe)
        if "doesn't exist" in str(err).lower():
            raise RenderError(INSTALL_HINT) from err
        raise


def noaa_txt_from_csv(csv_text: str) -> str:
    """The whitespace-separated NOAA .txt layout (what pages that fetch the .txt file parse)."""
    out = ["# Mauna Loa monthly mean CO2 (txt layout rebuilt from the committed csv)"]
    for ln in csv_text.splitlines():
        if not ln or ln.startswith("#") or ln.startswith("year"):
            continue
        out.append("  ".join(ln.split(",")))
    return "\n".join(out) + "\n"


def render_page(
    page_path: str | Path,
    mapping_path: str | Path | None = None,
    csv_path: str | Path = DEFAULT_CSV,
    settle_ms: int = 300,
    timeout_ms: int = 60_000,
) -> Rendering:
    """Render `page_path` to mono float32 audio.

    The mapping comes from the page's own block, or from `mapping_path` for a page without one.
    With `render.virtual_clock` in the mapping, timers (`setInterval`, `setTimeout`) are run at
    audio time while the offline context is suspended, so pages that update the sound from a
    timer can be rendered too."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    html = Path(page_path).read_text(encoding="utf-8")
    mapping = read_mapping_file(mapping_path) if mapping_path else read_mapping(html)
    csv_bytes = Path(csv_path).read_bytes()
    txt_bytes = noaa_txt_from_csv(csv_bytes.decode("utf-8")).encode("utf-8")
    cfg = {
        "duration_s": mapping.time.duration_s,
        "sample_rate": mapping.sample_rate,
        "virtual_clock": mapping.virtual_clock,
    }
    init = INIT_JS.replace("__CFG__", json.dumps(cfg))
    page_url = PAGE_ORIGIN + "page.html"
    console: list[str] = []
    served: list[str] = []

    def handle(route):
        url = route.request.url
        if url == mapping.dataset_url:
            served.append(url)
        if url == page_url:
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html)
        elif url == mapping.dataset_url:
            is_txt = url.endswith(".txt")
            route.fulfill(
                status=200,
                content_type="text/plain; charset=utf-8" if is_txt else "text/csv; charset=utf-8",
                headers={"access-control-allow-origin": "*"},
                body=txt_bytes if is_txt else csv_bytes,
            )
        else:
            route.abort()

    with sync_playwright() as p:
        browser = _launch(p)
        try:
            context = browser.new_context(viewport={"width": 800, "height": 600})
            context.add_init_script(init)
            context.route("**/*", handle)
            page = context.new_page()
            page.on("console", lambda m: console.append(f"{m.type}: {m.text}"))
            page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
            page.goto(page_url, wait_until="load", timeout=timeout_ms)
            # Ready = the page says "Loaded"/"Error" in #status, or it has asked for its dataset and
            # had 1.5 s to parse it. The second rule is for pages without that convention, such as
            # the pages a real LLM wrote (README, Results 7).
            waited = served_at = 0
            while waited < timeout_ms:
                if page.evaluate(
                    "!!document.getElementById('status') && "
                    "/Loaded|Error/.test(document.getElementById('status').textContent)"
                ):
                    break
                if served and not served_at:
                    served_at = waited
                if served_at and waited - served_at >= 1500:
                    break
                page.wait_for_timeout(50)
                waited += 50
            else:
                raise RenderError(
                    "the page neither reported 'Loaded' in #status nor fetched its dataset"
                )
            page.click(mapping.start_selector, timeout=timeout_ms)
            if mapping.virtual_clock:
                page.wait_for_function(
                    "window.__sonicheck.ctx !== null", timeout=timeout_ms, polling=50
                )
                result = page.evaluate(RENDER_VIRTUAL_JS)
            else:
                # Wait until the page has stopped scheduling for `settle_ms`.
                try:
                    page.wait_for_function(
                        "(ms) => window.__sonicheck.ctx !== null && "
                        "performance.now() - window.__sonicheck.lastActivity > ms",
                        arg=settle_ms,
                        timeout=timeout_ms,
                        polling=50,
                    )
                except PlaywrightError as e:
                    if "Timeout" not in str(e):
                        raise
                    raise RenderError(
                        "the page keeps scheduling audio after start (timer driven?); "
                        "declare render.virtual_clock = true in its mapping"
                    ) from None
                result = page.evaluate(RENDER_JS)
            automation = page.evaluate("window.__sonicheck.log")
        finally:
            browser.close()
    if "error" in result:
        raise RenderError(result["error"] + "; console: " + " | ".join(console))
    audio = np.frombuffer(base64.b64decode(result["b64"]), dtype="<f4").astype(np.float32)
    if audio.size != result["n"]:
        raise RenderError("sample count mismatch")
    return Rendering(
        audio=audio,
        sample_rate=int(result["sample_rate"]),
        automation=automation,
        mapping=mapping,
        console=console,
    )
