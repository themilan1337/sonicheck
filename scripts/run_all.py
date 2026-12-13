"""Render and check every page in pages/, write results/ (reports, figures, summary).

    uv run python scripts/run_all.py            # all pages (about 5 to 15 minutes on 2 threads)
    uv run python scripts/run_all.py pages/co2_pitch_ok.html ...   # some pages

Expected outcome of each page (what a correct checker must say) is in
src/sonicheck/expected_outcomes.py. The
script exits 1 if any page gets a different verdict or primary reason than expected.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from revised import revise  # noqa: E402

from sonicheck.cli import check_one  # noqa: E402
from sonicheck.expected_outcomes import EXPECTED, EXPECTED_REVISED  # noqa: E402
from sonicheck.mapping import extract_block  # noqa: E402
from sonicheck.render import render_page  # noqa: E402


def revised_rows(out: Path, pages: list[Path]) -> int:
    """The two FM pages with the revised measurements -> results/summary_revised.csv."""
    rows, bad = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for page in pages:
            if page.stem not in EXPECTED_REVISED:
                continue
            raw = json.loads(extract_block(page.read_text(encoding="utf-8")))
            mapping = Path(tmp) / f"{page.stem}.json"
            # modulation index x 220 Hz (the modulator frequency in the page code) = deviation in Hz
            mapping.write_text(json.dumps(revise(raw, 220, 220, output_scale=220)))
            rep = check_one(page, out / "revised", None, mapping)
            for ch in rep["channels"]:
                exp = EXPECTED_REVISED[page.stem][ch["dimension"]]
                got = ch["primary_reason"]
                bad += exp != got
                chk = {c["name"]: c["value"] for c in ch["checks"]}
                rows.append(
                    {
                        "page": page.stem,
                        "dimension": ch["dimension"],
                        "verdict": "PASS" if ch["passed"] else "FAIL",
                        "primary_reason": got or "",
                        "expected_reason": exp or "",
                        "as_expected": exp == got,
                        "rank_corr": chk.get("spearman_signed"),
                        "nrmse": chk.get("nrmse"),
                        "trend_agreement": chk.get("trend_agreement"),
                        "detail_corr": chk.get("detail_corr"),
                    }
                )
                print(
                    f"{page.stem:40s} {ch['dimension']:10s} (revised) {got or 'PASS':14s} "
                    f"expected {exp or 'PASS'}{'' if exp == got else '   <-- MISMATCH'}"
                )
    if rows:
        out.mkdir(exist_ok=True)
        with open(out / "summary_revised.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return bad


def main() -> int:
    out = ROOT / "results"
    pages = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "pages").glob("*.html"))
    rows, bad = [], 0
    for page in pages:
        rep = check_one(page, out, wav_dir=ROOT / "data" / "cache" / "wav")
        for ch in rep["channels"]:
            exp = EXPECTED.get(page.stem, {}).get(ch["dimension"], "?")
            got = ch["primary_reason"]
            match = exp == got
            bad += 0 if match else 1
            chk = {c["name"]: c["value"] for c in ch["checks"]}
            rows.append(
                {
                    "page": page.stem,
                    "dimension": ch["dimension"],
                    "verdict": "PASS" if ch["passed"] else "FAIL",
                    "primary_reason": got or "",
                    "expected_reason": exp or "",
                    "as_expected": match,
                    "all_failures": " ".join(ch["failures"]),
                    "rank_corr": chk.get("spearman_signed"),
                    "linear_corr": chk.get("pearson_signed"),
                    "nrmse": chk.get("nrmse"),
                    "delay_s": chk.get("lag_s"),
                    "delay_range_s": chk.get("lag_range_s"),
                    "trend_agreement": chk.get("trend_agreement"),
                    "detail_corr": chk.get("detail_corr"),
                    "drift_windows": len(ch["drift_windows"]),
                    "diagnosis": " | ".join(ch["diagnosis"]),
                    "audio_sha256": rep["audio_sha256"][:16],
                }
            )
            print(
                f"{page.stem:40s} {ch['dimension']:10s} {got or 'PASS':16s} expected {exp or 'PASS'}"
                f"{'' if match else '   <-- MISMATCH'}"
            )
    if len(pages) == len(EXPECTED):
        # determinism: render the correct pitch page twice more and compare hashes
        shas = {render_page(ROOT / "pages" / "co2_pitch_ok.html").sha256 for _ in range(2)}
        det = {
            "page": "co2_pitch_ok",
            "renders": 2,
            "identical": len(shas) == 1,
            "sha256": sorted(shas),
        }
        (out / "determinism.json").write_text(json.dumps(det, indent=2), encoding="utf-8")
        print("determinism:", det)
    bad += revised_rows(out, pages)
    out.mkdir(exist_ok=True)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    data_sha = hashlib.sha256((ROOT / "data/noaa_gml/co2_mm_mlo.csv").read_bytes()).hexdigest()
    (out / "data_sha256.txt").write_text(data_sha + "  data/noaa_gml/co2_mm_mlo.csv\n")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
