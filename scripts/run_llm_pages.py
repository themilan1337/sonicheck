"""Check the pages a Claude model wrote (llm_pages/, made by scripts/generate_llm_pages.py).

    uv run python scripts/run_llm_pages.py

For every page it runs the checker and writes results/llm_pages/summary.csv, summary.md, one JSON
report and one figure per channel. Four kinds of rows, named in the `source` column:

  own block       the mapping block the page carries (pages made from the prompt that asks for one)
  our sidecar     a mapping WE wrote from the page's code (pages made from Chafe's original prompt;
                  llm_pages/<stem>.mapping.json, `declared_by` says so). Not the page's own claim.
  node-named copy the page's own block plus `node` (which GainNode is which, read by us from the code),
                  used only for the scheduled-values check, which needs the node to tell two GainNodes apart
  CONTROL         the page's own block with the loudness polarity flipped on purpose; the checker
                  is expected to FAIL it (a check that it is not vacuous on real pages)

Needs headless Chromium. Takes about 3 to 5 minutes.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from revised import revise  # noqa: E402

from sonicheck.cli import check_one  # noqa: E402
from sonicheck.mapping import extract_block  # noqa: E402

PAGES = ROOT / "llm_pages"
OUT = ROOT / "results" / "llm_pages"
# Read from each page's code: the FM depth gain is created first (GainNode#1), the amplitude gain second.
NODES = {"brightness": "GainNode#1", "loudness": "GainNode#2"}
# Carrier and modulator frequency of each page, read from its code by us: block_1 `CARRIER = 220,
# MOD_FREQ = 220`, block_2 `CARRIER_HZ = 220, MOD_HZ = 110`, block_3 `CARRIER = 220, MOD = 220`,
# original_1 `CARRIER = 220, MODF = 220`, original_2 `CARRIER = 220` with `RATIO = 1`.
FM = {
    "block_1": (220, 220),
    "block_2": (220, 110),
    "block_3": (220, 220),
    "original_1": (220, 220),
    "original_2": (220, 220),
}
FIELDS = [
    "page",
    "source",
    "dimension",
    "verdict",
    "primary_reason",
    "rank_corr",
    "linear_corr",
    "nrmse",
    "lag_s",
    "trend_agreement",
    "detail_corr",
    "scheduled_values_check",
]


def check(name, page: Path, source: str, mapping: Path | None, rows: list[dict]) -> None:
    rep = check_one(page, OUT / name, None, mapping)
    notes = " | ".join(n for n in rep["code_notes"])
    for ch in rep["channels"]:
        c = {k["name"]: k["value"] for k in ch["checks"]}
        note = next((n for n in rep["code_notes"] if n.startswith(ch["channel_id"] + ":")), "")
        rows.append(
            {
                "page": page.stem if name == "own" else f"{page.stem} ({name})",
                "source": source,
                "dimension": ch["dimension"],
                "verdict": "PASS" if ch["passed"] else "FAIL",
                "primary_reason": ch["primary_reason"] or "",
                "rank_corr": c.get("spearman_signed"),
                "linear_corr": c.get("pearson_signed"),
                "nrmse": c.get("nrmse"),
                "lag_s": c.get("lag_s"),
                "trend_agreement": c.get("trend_agreement"),
                "detail_corr": c.get("detail_corr"),
                "scheduled_values_check": note or notes,
            }
        )
    print(
        page.stem,
        source,
        [(c["dimension"], c["passed"], c["primary_reason"]) for c in rep["channels"]],
    )


def main() -> int:
    shutil.rmtree(OUT, ignore_errors=True)
    rows: list[dict] = []
    tmp = Path(tempfile.mkdtemp())
    for page in sorted(PAGES.glob("*.html")):
        side = page.with_suffix(".mapping.json")
        has_block = True
        try:
            block = json.loads(extract_block(page.read_text(encoding="utf-8")))
        except Exception:
            has_block = False
        if not has_block:
            if side.exists():
                check("own", page, "our sidecar", side, rows)
                f = tmp / f"{page.stem}.revised.json"
                f.write_text(json.dumps(revise(json.loads(side.read_text()), *FM[page.stem])))
                check("revised", page, "revised (fm_depth fit, peak loudness)", f, rows)
            else:
                rows.append(
                    {
                        "page": page.stem,
                        "source": "none",
                        "verdict": "NOT_CHECKABLE",
                        "primary_reason": "no mapping block and no sidecar",
                    }
                )
            continue
        check("own", page, "own block", None, rows)
        named = json.loads(json.dumps(block))
        for ch in named["channels"]:
            ch["node"] = NODES.get(ch["dimension"], "")
        f = tmp / f"{page.stem}.nodes.json"
        f.write_text(json.dumps(named))
        check("node-named", page, "node-named copy", f, rows)
        f = tmp / f"{page.stem}.revised.json"
        f.write_text(json.dumps(revise(named, *FM[page.stem])))
        check("revised", page, "revised (fm_depth fit, peak loudness)", f, rows)
        flipped = json.loads(json.dumps(block))
        for ch in flipped["channels"]:
            if ch["dimension"] == "loudness":
                ch["polarity"] = "negative"
        f = tmp / f"{page.stem}.control.json"
        f.write_text(json.dumps(flipped))
        check("control", page, "CONTROL (polarity flipped)", f, rows)
    # sidecar pages get the node-named scheduled-values check through their sidecar (already named)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
