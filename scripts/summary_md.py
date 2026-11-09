"""Write results/summary.md (a markdown table) from results/summary.csv.

uv run python scripts/summary_md.py
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt(x: str) -> str:
    try:
        return f"{float(x):.3f}"
    except ValueError:
        return "n/a"


def main() -> None:
    with open(ROOT / "results" / "summary.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    head = (
        "| page | dimension | verdict | primary reason | rank corr | linear corr | nrmse | "
        "delay (s) | delay change (s) | trend agreement | detail corr | drift windows |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        lines.append(
            f"| {r['page']} | {r['dimension']} | {r['verdict']} | {r['primary_reason'] or '-'} | "
            f"{fmt(r['rank_corr'])} | {fmt(r['linear_corr'])} | {fmt(r['nrmse'])} | "
            f"{fmt(r['delay_s'])} | {fmt(r['delay_range_s'])} | {fmt(r['trend_agreement'])} | "
            f"{fmt(r['detail_corr'])} | {r['drift_windows']} |"
        )
    (ROOT / "results" / "summary.md").write_text(head + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
