"""Does a perceptual loudness model remove the loudness failure?

    uv run --with mosqito --with pandas --with openpyxl --with numba python scripts/loudness_models.py

For the two pages written from Chafe's prompt (llm_pages/original_*.html) and for the same pages with the
modulator moved off the carrier (the control of scripts/investigate_loudness_fm.py), it measures the sound in
0.4 s windows with four models and compares each with the declared gain, in dB, after removing one constant
offset:

  rms          root mean square (what the checker used)
  peak         largest absolute sample (what the gain sets)
  k_weighted   ITU-R BS.1770 K-weighted mean square, -0.691 + 10 log10(z), no gating (one window)
  zwicker      ISO 532-1:2017 stationary loudness through MoSQITo (sones, converted to phon)

The page is rendered at 48 kHz, which both BS.1770 (its filter coefficients are for 48 kHz) and MoSQITo ask
for. Zwicker loudness depends on the absolute level, which a web page does not fix: here a sine of
amplitude 1.0 is taken as 100 dB SPL (digital RMS 0.7071 = 2 Pa). Read the Zwicker column as the direction
and rough size of the effect, not as a calibrated value; nobody has listened to these pages.

Writes results/findings/loudness_models.csv. Needs headless Chromium.
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from investigate_loudness_fm import CONTROLS, PAGES, scheduled  # noqa: E402

from sonicheck.render import render_page  # noqa: E402

OUT = ROOT / "results" / "findings"
WINDOW_S = 0.4
PA_PER_UNIT = 2.0 / np.sqrt(0.5)  # amplitude 1.0 (RMS 0.7071) = 2 Pa = 100 dB SPL


def k_weight(y: np.ndarray) -> np.ndarray:
    """ITU-R BS.1770 pre-filter (shelf) then RLB high-pass, coefficients for 48 kHz (Tables 1 and 2)."""
    shelf_b = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    shelf_a = [1.0, -1.69065929318241, 0.73248077421585]
    rlb_b, rlb_a = [1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]
    return lfilter(rlb_b, rlb_a, lfilter(shelf_b, shelf_a, y))


def models(win: np.ndarray, win_k: np.ndarray, fs: int) -> dict[str, float]:
    from mosqito.sq_metrics import loudness_zwst

    sone, _, _ = loudness_zwst(win * PA_PER_UNIT, fs)
    return {
        "rms": 20 * np.log10(np.sqrt(np.mean(win**2))),
        "peak": 20 * np.log10(np.max(np.abs(win))),
        "k_weighted": -0.691 + 10 * np.log10(np.mean(win_k**2)),
        "zwicker": 40 + 10 * np.log2(max(float(sone), 1e-6)),
    }


def one(stem: str, html_path: Path, mapping_path: Path, label: str) -> list[dict]:
    r = render_page(html_path, mapping_path)
    assert r.sample_rate == 48000
    tg, g = scheduled(r.automation, "GainNode#2")
    y = r.audio.astype(float)
    yk = k_weight(y)
    n = int(WINDOW_S * r.sample_rate)
    rows = []
    for t in np.arange(2.0, tg.max() - 3.0, 2.0):
        i = int(t * r.sample_rate)
        m = models(y[i : i + n], yk[i : i + n], r.sample_rate)
        m["declared"] = 20 * np.log10(np.interp(t + WINDOW_S / 2, tg, g))
        rows.append(m)
    out = []
    declared = np.array([m["declared"] for m in rows])
    for name in ("rms", "peak", "k_weighted", "zwicker"):
        dev = np.array([m[name] for m in rows]) - declared
        dev -= np.median(dev)
        out.append(
            {
                "page": stem,
                "variant": label,
                "model": name,
                "windows": len(rows),
                "declared_range_db": round(float(np.ptp(declared)), 2),
                "dev_min_db": round(float(dev.min()), 2),
                "dev_max_db": round(float(dev.max()), 2),
                "dev_std_db": round(float(dev.std()), 2),
            }
        )
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem, (old, new) in CONTROLS.items():
            side = PAGES / f"{stem}.mapping.json"
            html = (PAGES / f"{stem}.html").read_text(encoding="utf-8")
            rows += one(stem, PAGES / f"{stem}.html", side, "original (modulator = carrier)")
            ctl = Path(tmp) / f"{stem}.control.html"
            ctl.write_text(html.replace(old, new), encoding="utf-8")
            rows += one(stem, ctl, side, "control (modulator 311 Hz)")
    with (OUT / "loudness_models.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"{r['page']:11s} {r['variant']:31s} {r['model']:11s} "
            f"{r['dev_min_db']:+6.2f} to {r['dev_max_db']:+6.2f} dB (std {r['dev_std_db']:.2f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
