"""Read and validate the machine-readable mapping block of a sonification page.

A page declares what it did in one JSON script tag:

    <script type="application/json" id="sonification-mapping"> {...} </script>

Schema "sonification-mapping/1" (see README, section "Mapping block"):
  dataset  : {url, column, unit}
  time     : {duration_s, audio_start_s, audio_end_s, map: "index-linear"}
  render   : {sample_rate, start_selector, virtual_clock (optional)}
  channels : [{id, dimension, audio_param, data_range, output_range, unit, scale, polarity}]
             optional per channel: smooth_s, node, measure ("rms" or "peak", loudness),
             carrier_hz and modulator_hz (fm_depth: the FM tone's two frequencies; fm_carrier: modulator_hz)

The checker never trusts the block for what the sound *does*; it only uses it as the claim to
test. `static_check` additionally compares the claim with what the page's code asked the Web
Audio graph to do.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "sonification-mapping/1"
DIMENSIONS = ("pitch", "loudness", "brightness", "tempo", "fm_depth", "fm_carrier")
MEASURES = ("rms", "peak")
SCALES = ("linear", "log")
POLARITIES = ("positive", "negative")

_BLOCK_RE = re.compile(
    r"<script[^>]*type=[\"']application/json[\"'][^>]*id=[\"']sonification-mapping[\"'][^>]*>"
    r"(.*?)</script>",
    re.S | re.I,
)
_BLOCK_RE_ALT = re.compile(
    r"<script[^>]*id=[\"']sonification-mapping[\"'][^>]*type=[\"']application/json[\"'][^>]*>"
    r"(.*?)</script>",
    re.S | re.I,
)


class MappingError(ValueError):
    """The page has no usable mapping declaration."""


@dataclass(frozen=True)
class Channel:
    id: str
    dimension: str
    audio_param: str
    data_range: tuple[float, float]
    output_range: tuple[float, float]
    unit: str
    scale: str
    polarity: str
    smooth_s: float = 0.0  # median-filter the measurement over this many seconds (see README)
    node: str = (
        ""  # optional "GainNode#2": the 2nd GainNode the page created (tells two GainNodes apart)
    )
    measure: str = "rms"  # loudness only: "rms" (energy) or "peak" (amplitude envelope, README)
    carrier_hz: float = 0.0  # fm_depth: declared carrier frequency (0 = not declared)
    modulator_hz: float = 0.0  # fm_depth, fm_carrier: declared modulator frequency (0 = not)

    @property
    def polarity_sign(self) -> int:
        return 1 if self.polarity == "positive" else -1

    def norm(self, values: np.ndarray) -> np.ndarray:
        lo, hi = self.data_range
        return np.clip((np.asarray(values, dtype=float) - lo) / (hi - lo), 0.0, 1.0)

    def to_output(self, values: np.ndarray) -> np.ndarray:
        """Declared mapping: data values -> expected value of the sound parameter."""
        n = self.norm(values)
        if self.polarity == "negative":
            n = 1.0 - n
        lo, hi = self.output_range
        if self.scale == "log":
            return lo * (hi / lo) ** n
        return lo + n * (hi - lo)


@dataclass(frozen=True)
class TimeSpec:
    duration_s: float
    audio_start_s: float
    audio_end_s: float
    map: str = "index-linear"

    def sample_times(self, n: int) -> np.ndarray:
        """Audio time at which data sample i sounds (equal spacing in sample index)."""
        return np.linspace(self.audio_start_s, self.audio_end_s, n)


@dataclass(frozen=True)
class Mapping:
    dataset_url: str
    dataset_column: str
    dataset_unit: str
    time: TimeSpec
    sample_rate: int
    start_selector: str
    virtual_clock: bool
    channels: tuple[Channel, ...]
    raw: dict = field(default_factory=dict, compare=False)


def extract_block(html: str) -> str:
    m = _BLOCK_RE.search(html) or _BLOCK_RE_ALT.search(html)
    if not m:
        raise MappingError("no <script type='application/json' id='sonification-mapping'> block")
    return m.group(1).strip()


def _pair(name: str, v) -> tuple[float, float]:
    if not (isinstance(v, list | tuple) and len(v) == 2):
        raise MappingError(f"{name} must be [low, high]")
    a, b = float(v[0]), float(v[1])
    if not (np.isfinite(a) and np.isfinite(b)) or a == b:
        raise MappingError(f"{name} must be two different finite numbers")
    return a, b


def _param_name(text: str) -> str:
    """'GainNode.gain (modGain, drives ...)' -> 'GainNode.gain'. Pages written by a model put prose
    after the name (2 of the 3 pages in README Results 7); the name is the part the checker needs."""
    m = re.match(r"\s*([A-Za-z]+Node\.[A-Za-z]+)\b", text)
    return m.group(1) if m else text


def parse_mapping(raw: dict) -> Mapping:
    if raw.get("schema") != SCHEMA:
        raise MappingError(f"schema must be {SCHEMA!r}")
    try:
        ds, tm, rd = raw["dataset"], raw["time"], raw["render"]
        chans = raw["channels"]
    except KeyError as e:
        raise MappingError(f"missing key {e}") from None
    if not chans:
        raise MappingError("no channels declared")
    channels = []
    for c in chans:
        dim = c.get("dimension")
        if dim not in DIMENSIONS:
            raise MappingError(f"dimension must be one of {DIMENSIONS}, got {dim!r}")
        scale = c.get("scale", "linear")
        if scale not in SCALES:
            raise MappingError(f"scale must be one of {SCALES}")
        pol = c.get("polarity", "positive")
        if pol not in POLARITIES:
            raise MappingError(f"polarity must be one of {POLARITIES}")
        out = _pair("output_range", c.get("output_range"))
        if scale == "log" and min(out) <= 0:
            raise MappingError("log scale needs a positive output_range")
        measure = str(c.get("measure", "rms"))
        if measure not in MEASURES or (measure != "rms" and dim != "loudness"):
            raise MappingError(f"measure must be one of {MEASURES} and only applies to loudness")
        carrier, modulator = float(c.get("carrier_hz", 0.0)), float(c.get("modulator_hz", 0.0))
        ok_freqs = (
            (dim == "fm_depth" and carrier > 0 and modulator > 0)
            or (dim == "fm_carrier" and carrier == 0 and modulator >= 0)
            or not (carrier or modulator)
        )
        if not ok_freqs:
            raise MappingError(
                "carrier_hz and modulator_hz go together, positive, on fm_depth; "
                "fm_carrier takes modulator_hz only"
            )
        channels.append(
            Channel(
                id=str(c.get("id", dim)),
                dimension=dim,
                audio_param=_param_name(str(c.get("audio_param", ""))),
                data_range=_pair("data_range", c.get("data_range")),
                output_range=out,
                unit=str(c.get("unit", "")),
                scale=scale,
                polarity=pol,
                smooth_s=float(c.get("smooth_s", 0.0)),
                node=str(c.get("node", "")),
                measure=measure,
                carrier_hz=carrier,
                modulator_hz=modulator,
            )
        )
    t = TimeSpec(
        duration_s=float(tm["duration_s"]),
        audio_start_s=float(tm["audio_start_s"]),
        audio_end_s=float(tm["audio_end_s"]),
        map=tm.get("map", "index-linear"),
    )
    if t.map != "index-linear":
        raise MappingError("only time.map = 'index-linear' is supported")
    if not (0 <= t.audio_start_s < t.audio_end_s <= t.duration_s):
        raise MappingError("need 0 <= audio_start_s < audio_end_s <= duration_s")
    return Mapping(
        dataset_url=str(ds["url"]),
        dataset_column=str(ds.get("column", "average")),
        dataset_unit=str(ds.get("unit", "")),
        time=t,
        sample_rate=int(rd.get("sample_rate", 48000)),
        start_selector=str(rd.get("start_selector", "#start")),
        virtual_clock=bool(rd.get("virtual_clock", False)),
        channels=tuple(channels),
        raw=raw,
    )


def read_mapping_file(path) -> Mapping:
    """Mapping declared in a separate JSON file (for pages that carry no block of their own)."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise MappingError(f"mapping file is not valid JSON: {e}") from None
    return parse_mapping(raw)


def read_mapping(html: str) -> Mapping:
    try:
        raw = json.loads(extract_block(html))
    except json.JSONDecodeError as e:
        raise MappingError(f"mapping block is not valid JSON: {e}") from None
    return parse_mapping(raw)


# --- static check: does the page's code automate the parameter it declares? -----------------

_AUTOMATION_RE = re.compile(
    r"\.(frequency|gain|detune|playbackRate|Q|pan|delayTime)\."
    r"(setValueAtTime|linearRampToValueAtTime|exponentialRampToValueAtTime|"
    r"setTargetAtTime|setValueCurveAtTime)\b"
)


def static_automated_params(html: str) -> set[str]:
    """AudioParam names (e.g. 'frequency', 'gain') the page script calls an automation method on.

    Heuristic text match on the page source. It cannot tell two GainNodes apart and misses
    automation hidden behind helper functions that take the param as an argument.
    """
    return {m.group(1) for m in _AUTOMATION_RE.finditer(html)}


def declared_param_name(audio_param: str) -> str:
    """'OscillatorNode.frequency' -> 'frequency'."""
    return audio_param.rsplit(".", 1)[-1]
