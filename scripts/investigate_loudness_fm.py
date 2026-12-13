"""Why did the loudness check fail on the pages written from Chafe's prompt?

    uv run python scripts/investigate_loudness_fm.py

Both pages (llm_pages/original_1.html, original_2.html) play an FM tone whose carrier and modulator
share one frequency (220 Hz, ratio 1:1) and set the loudness through a gain after the FM. The check
measured the RMS and found it departing from the declared gain by up to 1.6 dB. Three experiments:

  A  Theory. For sin(th - I cos th) (carrier = modulator frequency) the negative sidebands fold onto the
     positive ones and the mean power is (1 + J2(2 I)) / 2, not 1/2. With the index I the page
     scheduled and the gain it scheduled, predict the RMS and compare with the rendered audio.
  B  Control. The same two pages with the modulator moved off the carrier (ratio 311/220, not a
     whole number): the folding no longer adds up, the RMS should stop depending on the index, and
     the unchanged check should pass.
  C  Amplitude envelope. The peak amplitude per frame, which is what the gain sets, against the same
     declared gain.

Writes results/findings/loudness_fm.json (all numbers) and prints a summary. Needs headless Chromium.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import jv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonicheck.checker import check_rendering  # noqa: E402
from sonicheck.data import load_noaa_csv  # noqa: E402
from sonicheck.extract import extract_loudness, extract_loudness_peak, to_analysis_rate  # noqa: E402
from sonicheck.render import render_page  # noqa: E402

PAGES = ROOT / "llm_pages"
OUT = ROOT / "results" / "findings"
# (stem, source text of the modulator frequency in the page, replacement for the control)
CONTROLS = {
    "original_1": ("const CARRIER = 220, MODF = 220;", "const CARRIER = 220, MODF = 311;"),
    "original_2": ("const RATIO     = 1;", "const RATIO     = 311 / 220;"),
}


def scheduled(automation, node):
    ev = sorted(
        (e["time"], e["value"])
        for e in automation
        if e["param"] == "GainNode.gain" and e.get("node") == node and e.get("time") is not None
    )
    return np.array([a for a, _ in ev]), np.array([b for _, b in ev])


def experiment_a(stem: str) -> dict:
    """Predicted against measured RMS, on the page's own audio."""
    r = render_page(PAGES / f"{stem}.html", PAGES / f"{stem}.mapping.json")
    tg, g = scheduled(r.automation, "GainNode#2")  # amplitude gain
    td, dev = scheduled(r.automation, "GainNode#1")  # FM depth in Hz (index x modulator frequency)
    sr, y = r.sample_rate, r.audio.astype(float)
    rows = []
    for t in np.arange(2.0, tg.max() - 3.0, 0.5):
        win = y[int(t * sr) : int((t + 0.2) * sr)]
        gain, index = np.interp(t + 0.1, tg, g), np.interp(t + 0.1, td, dev) / 220.0
        measured = float(np.sqrt(np.mean(win**2)))
        naive = gain / np.sqrt(2)
        predicted = naive * float(np.sqrt(1 + jv(2, 2 * index)))
        rows.append(
            {
                "t": float(t),
                "index": float(index),
                "gain": float(gain),
                "measured_db_vs_gain": float(20 * np.log10(measured / naive)),
                "predicted_db_vs_gain": float(20 * np.log10(predicted / naive)),
                "peak_db_vs_gain": float(20 * np.log10(np.max(np.abs(win)) / gain)),
            }
        )
    meas = np.array([x["measured_db_vs_gain"] for x in rows])
    pred = np.array([x["predicted_db_vs_gain"] for x in rows])
    return {
        "page": stem,
        "windows": len(rows),
        "measured_db_vs_gain_min": float(meas.min()),
        "measured_db_vs_gain_max": float(meas.max()),
        "peak_db_vs_gain_min": float(min(x["peak_db_vs_gain"] for x in rows)),
        "peak_db_vs_gain_max": float(max(x["peak_db_vs_gain"] for x in rows)),
        "max_abs_error_theory_db": float(np.max(np.abs(meas - pred))),
        "rows": rows,
    }


def check_variant(html: str, mapping_path: Path, loudness_measure: str) -> dict:
    """Render `html` with the loudness channel of `mapping_path` and report that channel."""
    raw = json.loads(mapping_path.read_text())
    raw["channels"] = [c for c in raw["channels"] if c["dimension"] == "loudness"]
    raw["channels"][0]["measure"] = loudness_measure
    with tempfile.TemporaryDirectory() as tmp:
        page, mp = Path(tmp) / "p.html", Path(tmp) / "m.json"
        page.write_text(html, encoding="utf-8")
        mp.write_text(json.dumps(raw))
        rendering = render_page(page, mp)
        rep = check_rendering(rendering, load_noaa_csv(), page_name="variant", html=html)
        y = to_analysis_rate(rendering.audio, rendering.sample_rate)
    ch = rep.channels[0]
    checks = {c.name: c.value for c in ch.checks}
    s = extract_loudness_peak(y) if loudness_measure == "peak" else extract_loudness(y)
    return {
        "measure": loudness_measure,
        "verdict": "PASS" if ch.passed else "FAIL",
        "reason": ch.primary_reason,
        "rank_corr": checks.get("spearman_signed"),
        "nrmse": checks.get("nrmse"),
        "trend_agreement": checks.get("trend_agreement"),
        "detail_corr": checks.get("detail_corr"),
        "n_frames": int(s.t.size),
    }


def experiments_b_and_c(stem: str) -> dict:
    side = PAGES / f"{stem}.mapping.json"
    html = (PAGES / f"{stem}.html").read_text(encoding="utf-8")
    old, new = CONTROLS[stem]
    assert html.count(old) == 1, f"{stem}: the modulator line was not found exactly once"
    control = html.replace(old, new)
    return {
        "page": stem,
        "control_edit": f"{old.strip()}  ->  {new.strip()}",
        "original_rms": check_variant(html, side, "rms"),
        "original_peak": check_variant(html, side, "peak"),
        "control_rms": check_variant(control, side, "rms"),
        "control_peak": check_variant(control, side, "peak"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"A_theory": [], "B_C_control_and_peak": []}
    for stem in CONTROLS:
        a = experiment_a(stem)
        result["A_theory"].append(a)
        print(
            f"A {stem}: RMS against the declared gain {a['measured_db_vs_gain_min']:+.2f} to "
            f"{a['measured_db_vs_gain_max']:+.2f} dB; theory sqrt(1+J2(2I)) misses by at most "
            f"{a['max_abs_error_theory_db']:.2f} dB over {a['windows']} windows"
        )
    for stem in CONTROLS:
        bc = experiments_b_and_c(stem)
        result["B_C_control_and_peak"].append(bc)
        for k in ("original_rms", "original_peak", "control_rms", "control_peak"):
            v = bc[k]
            print(f"B/C {stem} {k}: {v['verdict']} {v['reason'] or ''} rank {v['rank_corr']:.4f}")
    (OUT / "loudness_fm.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
