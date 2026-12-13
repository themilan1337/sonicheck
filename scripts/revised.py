"""Build the revised mapping of a page: FM depth measured as a deviation, loudness as the amplitude.

The mappings the pages declare (or our sidecars declare for them) ask for `brightness`, the spectral
centroid with a free gain and offset, and for `loudness` as RMS. The revised mapping asks for what the
pages actually set: `fm_depth`, the peak frequency deviation in Hz (measured by fitting the FM
spectrum, which needs the carrier and modulator frequency, read from each page's code), and
`loudness` with `measure: peak`, the amplitude envelope. Used by run_all.py and run_llm_pages.py; the numbers it writes sit next to the unrevised ones, never in their place.
"""

from __future__ import annotations

import copy


def revise(raw: dict, carrier_hz: float, modulator_hz: float, output_scale: float = 1.0) -> dict:
    """`output_scale` turns an FM index range into a deviation range (index x modulator frequency)."""
    out = copy.deepcopy(raw)
    out["declared_by"] = (
        f"{raw.get('declared_by', 'the page')}; revised for the FM-depth and peak-loudness "
        "measurements by scripts/revised.py"
    )
    for ch in out["channels"]:
        if ch["dimension"] == "brightness":
            ch["dimension"] = "fm_depth"
            ch["carrier_hz"], ch["modulator_hz"] = carrier_hz, modulator_hz
            ch["output_range"] = [v * output_scale for v in ch["output_range"]]
            ch["unit"] = "Hz peak deviation"
        elif ch["dimension"] == "loudness":
            ch["measure"] = "peak"
    return out
