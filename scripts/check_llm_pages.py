"""Check the pages an LLM wrote from the prepared prompt.

    uv run python scripts/check_llm_pages.py pages_llm

Rows in results/llm_pages/summary.csv come from pages saved by the person who ran the model. The folder
must hold those saved pages (`*.html`) and a `PROVENANCE.md` made from templates/PROVENANCE_TEMPLATE.md, with
every `[FILL: ...]` replaced by that person. The script refuses (exit 2) when the file is missing, still
holds `[FILL`, or has an empty or template-looking name, model or date, so nothing runs until that step is
done. This is a courtesy check, not a proof: nothing in a file can show who typed it, so the record stays
honest only because the person who ran the model fills it in. A page that carries no mapping block and has no sidecar
`<stem>.mapping.json` is reported as NOT_CHECKABLE, which is a result, not an error. A page
that renders but fails gets its reason printed. The script never edits a page.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonicheck.cli import check_one  # noqa: E402
from sonicheck.mapping import MappingError, extract_block  # noqa: E402

MIN_PAGES = 3

FIELDS = [
    "page",
    "dimension",
    "verdict",
    "primary_reason",
    "provenance",
    "note",
]

TEMPLATE_HINTS = ("your full name", "model name and version", "yyyy", "written by you")


def model_name(provenance: str) -> str:
    m = re.search(r"^Model name[^:\n]*:\s*(.+)$", provenance, flags=re.M)
    return m.group(1).strip() if m else ""


def field(provenance: str, label: str) -> str:
    m = re.search(rf"^{label}[^:\n]*:[ \t]*(.*)$", provenance, flags=re.M)
    return m.group(1).strip() if m else ""


def incomplete_fields(provenance: str) -> list[str]:
    """Names of the required fields that are empty or still hold template text."""
    values = {
        "Name": field(provenance, "Name"),
        "Model name": field(provenance, "Model name"),
        "Date": field(provenance, "Date"),
    }
    bad = [k for k, v in values.items() if not v or any(h in v.lower() for h in TEMPLATE_HINTS)]
    if "Date" not in bad and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", values["Date"]):
        bad.append("Date")
    return bad


def has_mapping(page: Path) -> bool:
    if page.with_suffix(".mapping.json").exists():
        return True
    try:
        extract_block(page.read_text(encoding="utf-8"))
    except MappingError:
        return False
    return True


def run(folder: Path, out: Path) -> int:
    prov_file = folder / "PROVENANCE.md"
    if not prov_file.exists():
        print(
            f"refused: {prov_file} is missing. Copy templates/PROVENANCE_TEMPLATE.md there and "
            "fill every field yourself; nothing was run."
        )
        return 2
    prov = prov_file.read_text(encoding="utf-8")
    if "[FILL" in prov:
        print(f"refused: {prov_file} still holds [FILL text. Fill it yourself; nothing was run.")
        return 2
    bad = incomplete_fields(prov)
    if bad:
        print(
            f"refused: {prov_file} has an empty or template value for {', '.join(bad)}. "
            "Fill it yourself; nothing was run."
        )
        return 2
    source = model_name(prov)
    pages = sorted(folder.glob("*.html"))
    out.mkdir(parents=True, exist_ok=True)
    rows, with_block, passed = [], 0, 0
    for page in pages:
        if not has_mapping(page):
            rows.append(
                dict(
                    page=page.stem,
                    dimension="",
                    verdict="NOT_CHECKABLE",
                    primary_reason="NOT_CHECKABLE: no mapping block",
                    provenance=source,
                    note="",
                )
            )
            print(f"{page.stem}: NOT_CHECKABLE: no mapping block")
            continue
        with_block += 1
        sidecar = page.with_suffix(".mapping.json")
        try:
            rep = check_one(page, out, None, sidecar if sidecar.exists() else None)
        except Exception as e:  # a page that cannot be rendered is a result too
            rows.append(
                dict(
                    page=page.stem,
                    dimension="",
                    verdict="NOT_CHECKABLE",
                    primary_reason=f"RENDER_ERROR: {type(e).__name__}: {e}"[:200],
                    provenance=source,
                    note="",
                )
            )
            print(f"{page.stem}: RENDER_ERROR {type(e).__name__}")
            continue
        for ch in rep["channels"]:
            ok = bool(ch["passed"])
            passed += ok
            rows.append(
                dict(
                    page=page.stem,
                    dimension=ch["dimension"],
                    verdict="PASS" if ok else "FAIL",
                    primary_reason=ch["primary_reason"] or "",
                    provenance=source,
                    note="",
                )
            )
            print(
                f"{page.stem}: {ch['dimension']} "
                + ("PASS" if ok else f"FAIL {ch['primary_reason']}")
            )
    if len(pages) < MIN_PAGES:
        shortfall = (
            f"SHORTFALL: {len(pages)} page(s), fewer than {MIN_PAGES}; not the promised check"
        )
        if not rows:
            rows.append(
                dict(
                    page="",
                    dimension="",
                    verdict="NO_PAGES",
                    primary_reason="",
                    provenance=source,
                    note="",
                )
            )
        for r in rows:
            r["note"] = shortfall
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(pages)} pages, {with_block} with a mapping block, {passed} channels passed")
    if len(pages) < MIN_PAGES:
        print(f"fewer than {MIN_PAGES} pages: not enough for the README/EMAIL sentence")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_llm_pages.py <folder with pages and PROVENANCE.md>")
        return 2
    return run(Path(args[0]), ROOT / "results" / "llm_pages")


if __name__ == "__main__":
    raise SystemExit(main())
