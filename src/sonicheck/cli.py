"""Command line: render a page, check it, write the report and figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .checker import check_rendering
from .data import load_noaa_csv
from .extract import to_analysis_rate
from .plots import plot_channel
from .render import render_page
from .score import DEFAULT


def check_one(
    page: Path, out: Path, wav_dir: Path | None = None, mapping_path: Path | None = None
) -> dict:
    html = page.read_text(encoding="utf-8")
    rendering = render_page(page, mapping_path)
    data = load_noaa_csv(column=rendering.mapping.dataset_column)
    series_by_channel: dict = {}
    report = check_rendering(
        rendering, data, DEFAULT, page_name=page.stem, html=html, series_out=series_by_channel
    )
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "reports" / f"{page.stem}.json").write_text(
        json.dumps(report.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
    )
    y = to_analysis_rate(rendering.audio, rendering.sample_rate)
    for ch, rep in zip(rendering.mapping.channels, report.channels, strict=True):
        plot_channel(
            out / "figures" / f"{page.stem}__{ch.dimension}.png",
            y,
            series_by_channel[ch.id],
            ch,
            rendering.mapping,
            data.values,
            rep,
            page.stem,
        )
    if wav_dir is not None:
        wav_dir.mkdir(parents=True, exist_ok=True)
        sf.write(
            wav_dir / f"{page.stem}.wav", rendering.audio, rendering.sample_rate, subtype="FLOAT"
        )
    return report.to_dict()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sonicheck", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="render pages, check the declared dimension(s), write reports")
    c.add_argument("pages", nargs="+", type=Path)
    c.add_argument("--out", type=Path, default=Path("results"))
    c.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="JSON mapping declaration for a page that has no mapping block of its own",
    )
    c.add_argument("--wav-dir", type=Path, default=None, help="also write the rendered WAV here")
    args = ap.parse_args(argv)
    status = 0
    for page in args.pages:
        rep = check_one(page, args.out, args.wav_dir, args.mapping)
        for ch in rep["channels"]:
            line = "PASS" if ch["passed"] else f"FAIL {ch['primary_reason']}"
            print(f"{page.stem:45s} {ch['dimension']:10s} {line}")
            if not ch["passed"]:
                print(f"    {ch['reason_text']}")
                for d in ch["diagnosis"]:
                    print(f"    note: {d}")
        for w in rep["code_warnings"]:
            print(f"    code check (warning): {w}")
        for w in rep["code_notes"]:
            print(f"    code check: {w}")
        status |= 0 if rep["passed"] else 1
    np.seterr(all="warn")
    return status


if __name__ == "__main__":
    sys.exit(main())
