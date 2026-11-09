"""Load the NOAA GML Mauna Loa monthly CO2 record (co2_mm_mlo.csv)."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_CSV = Path(__file__).resolve().parents[2] / "data" / "noaa_gml" / "co2_mm_mlo.csv"


@dataclass(frozen=True)
class DataSeries:
    """One column of a monthly series, in file order."""

    name: str
    column: str
    decimal_date: np.ndarray
    values: np.ndarray

    def __len__(self) -> int:
        return len(self.values)


def parse_noaa_csv(text: str, column: str = "average") -> DataSeries:
    """Parse the NOAA GML csv text. Comment lines start with '#'.

    Rows whose value is negative or zero (NOAA uses -99.99 for missing) are dropped, as the
    test pages do. In the 2026-10-09 file no such rows occur in the 'average' column.
    """
    lines = [ln for ln in io.StringIO(text) if ln.strip() and not ln.startswith("#")]
    reader = csv.DictReader(lines)
    if reader.fieldnames is None or column not in reader.fieldnames:
        raise ValueError(f"column {column!r} not in {reader.fieldnames}")
    dates: list[float] = []
    vals: list[float] = []
    for row in reader:
        v = float(row[column])
        if v <= 0:
            continue
        dates.append(float(row["decimal date"]))
        vals.append(v)
    return DataSeries(
        name="NOAA GML Mauna Loa monthly mean CO2",
        column=column,
        decimal_date=np.asarray(dates),
        values=np.asarray(vals),
    )


def load_noaa_csv(path: str | Path = DEFAULT_CSV, column: str = "average") -> DataSeries:
    return parse_noaa_csv(Path(path).read_text(encoding="utf-8"), column=column)
