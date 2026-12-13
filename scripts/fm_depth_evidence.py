"""The numbers behind the FM-depth part of the findings note.

    uv run python scripts/fm_depth_evidence.py

1. results/findings/fm_fit_synthetic.csv: FM tones built by integrating a known deviation, carrier and
   modulator frequency (five ratios, five deviations), measured three ways: the old centroid after the best
   gain and offset (as the old check did), the spectral spread, and the new fit.
2. results/findings/fm_depth_original_1.csv: the page llm_pages/original_1.html. The deviation the page
   scheduled (its modulator gain, in Hz) against the same three measurements over time.

Needs headless Chromium for part 2. Takes about two minutes.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from investigate_loudness_fm import PAGES, scheduled  # noqa: E402

from sonicheck.extract import (  # noqa: E402
    ANALYSIS_SR,
    extract_brightness,
    extract_fm_depth,
    fm_deviation_spread,
    to_analysis_rate,
)
from sonicheck.render import render_page  # noqa: E402

OUT = ROOT / "results" / "findings"
RATIOS = [(220.0, 220.0), (220.0, 110.0), (220.0, 311.0), (440.0, 100.0), (1000.0, 137.0)]
DEVIATIONS = [15.0, 60.0, 220.0, 700.0, 1700.0]


def oscillator_tone(carrier: float, modulator: float, dev: float, dur: float = 1.2) -> np.ndarray:
    """FM as two oscillators make it: the instantaneous frequency integrated (an independent
    construction from the checker's own synthesis; it carries the starting-index phase offset)."""
    t = np.arange(int(dur * ANALYSIS_SR)) / ANALYSIS_SR
    freq = carrier + dev * np.sin(2 * np.pi * modulator * t)
    return (0.3 * np.sin(2 * np.pi * np.cumsum(freq) / ANALYSIS_SR)).astype(np.float32)


def synthetic() -> list[dict]:
    """Centroid (old check), spread and fit on tones with a known deviation, built by integration."""
    rows = []
    for carrier, modulator in RATIOS:
        block = []
        for dev in DEVIATIONS:
            y = oscillator_tone(carrier, modulator, dev)
            block.append(
                {
                    "carrier_hz": carrier,
                    "modulator_hz": modulator,
                    "true_deviation_hz": dev,
                    "centroid_hz": float(np.median(extract_brightness(y).x)),
                    "spread_hz": fm_deviation_spread(y[: int(0.4 * ANALYSIS_SR)]),
                    "fit_hz": float(np.median(extract_fm_depth(y, carrier, modulator).x)),
                }
            )
        # the old check allowed a free gain and offset on the centroid: the best straight line
        a, b = np.polyfit(DEVIATIONS, [r["centroid_hz"] for r in block], 1)
        for r in block:
            r["centroid_calibrated_hz"] = (r["centroid_hz"] - b) / a
        rows += [{k: round(v, 1) for k, v in r.items()} for r in block]
    return rows


def page_series() -> list[dict]:
    r = render_page(PAGES / "original_1.html", PAGES / "original_1.mapping.json")
    y = to_analysis_rate(r.audio, r.sample_rate)
    td, dev = scheduled(r.automation, "GainNode#1")
    fit = extract_fm_depth(y, 220.0, 220.0)
    cent = extract_brightness(y)
    sel = (fit.t > 0.5) & (fit.t < 89.5) & fit.valid
    c = np.interp(fit.t[sel], cent.t, cent.x)
    declared = np.interp(fit.t[sel], td, dev)
    a, b = np.polyfit(declared, c, 1)  # the old check's free gain and offset
    return [
        {
            "t_s": round(float(t), 3),
            "declared_hz": round(float(d), 2),
            "fit_hz": round(float(f), 2),
            "centroid_calibrated_hz": round(float((cc - b) / a), 2),
        }
        for t, d, f, cc in zip(fit.t[sel], declared, fit.x[sel], c, strict=True)
    ]


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    syn = synthetic()
    write("fm_fit_synthetic.csv", syn)
    for col in ("centroid_calibrated_hz", "spread_hz", "fit_hz"):
        err = [abs(r[col] - r["true_deviation_hz"]) / r["true_deviation_hz"] for r in syn]
        print(f"synthetic, {col}: median relative error {np.median(err):.3f}, worst {max(err):.3f}")
    page = page_series()
    write("fm_depth_original_1.csv", page)
    d = np.array([r["declared_hz"] for r in page])
    for col in ("centroid_calibrated_hz", "fit_hz"):
        m = np.array([r[col] for r in page])
        print(f"original_1, {col}: median relative error {np.median(np.abs(m - d) / d):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
