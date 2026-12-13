# Test pages

Twelve standalone HTML pages, each a Web Audio sonification of the Mauna Loa monthly CO2 record with its mapping declared in a
JSON block (`<script type="application/json" id="sonification-mapping">`).

**What they are.** Test pages written for this repository in the style of what a language model produces for the
workshop prompt Chafe published (standalone HTML and JavaScript, Web Audio, data downloaded from NOAA, start
button, graph). They are not output of a workshop LLM, and no LLM API was called. They are generated from one
template by
`scripts/make_pages.py` (`uv run python scripts/make_pages.py --check` verifies the files are current).

Each page downloads the data from the NOAA URL it declares. In tests and in `sonicheck`, that request is
answered from `data/noaa_gml/co2_mm_mlo.csv`; every other request is blocked.

| Page | Declares | What the code actually does |
|---|---|---|
| `co2_pitch_ok` | pitch 220 to 880 Hz, log scale, 310 to 435 ppm | exactly that (triangle wave, exponential ramps) |
| `co2_pitch_BROKEN_wrong_mapping` | same | frequency stays at 440 Hz, the data drives the output gain |
| `co2_pitch_BROKEN_reversed` | same | normalisation inverted: more CO2, lower pitch |
| `co2_pitch_BROKEN_clipped` | same | 390 ppm hard-coded as top of range: the pitch saturates at 880 Hz from 390 ppm on |
| `co2_pitch_BROKEN_time_offset` | audio span 1 to 59 s | everything starts 3 s late |
| `co2_pitch_BROKEN_time_stretch` | audio span 1 to 59 s | fixed 74.5 ms per month, about 5.6 % too slow |
| `co2_pitch_BROKEN_scale_linear_hz` | log scale | linear steps in Hz (subtle: same end points, same order) |
| `co2_pitch_BROKEN_wrong_column` | column `average` | reads `deseasonalized` (subtle: trend right, seasonal cycle missing) |
| `co2_fm_ok` | brightness (FM modulation index 0.5 to 6) and loudness (gain 0.1 to 0.4) | exactly that (FM tone as in Chafe's prompt) |
| `co2_fm_BROKEN_index_constant` | same | index stays fixed, only the amplitude follows the data |
| `co2_tempo_ok` | tempo 2 to 10 clicks per second | exactly that |
| `co2_tempo_BROKEN_reversed` | same | higher CO2 slows the clicks |

The broken pages carry a `BUG` comment at the fault, for the human reader. The checker never reads
comments: it works from the rendered audio (and, as a separate heuristic, the recorded AudioParam
automation calls and a text search of the source).
