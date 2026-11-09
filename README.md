# sonicheck: does a generated sonification page still follow its data?

A checker for web-audio sonification pages. It plays a page offline in a headless browser, reads the mapping the
page declares, measures only the sound dimension the page says it uses, and scores that measurement against the data
curve. It started from a question put to Professor Chris Chafe (Stanford, CCRMA): when a prompt produces a
sonification, how do you check that the sound still follows the data? His answer: compare a signal analysis of the
sound with the curve, automate it, and look only at the sound dimension the data was mapped to.

Test signal: the NOAA GML Mauna Loa monthly CO2 record (committed copy, terms in `data/noaa_gml/README.md`).
Status: an early version, tried on twelve test pages and on five pages that `claude-sonnet-5-5` wrote. Read
Limits before relying on any result.

## How it works

- `src/sonicheck/render.py`: renders a page to audio with headless Chromium (Playwright) and an
  `OfflineAudioContext`. The page's request for the NOAA file is answered from the committed copy and every other
  request is blocked. It also records every `AudioParam` automation call. An optional virtual clock handles pages that
  update the sound from `setInterval`.
- `src/sonicheck/mapping.py`: reads the mapping block the page carries (below).
- `src/sonicheck/extract.py`: one extractor per dimension. Pitch: pYIN (`librosa.pyin`). Loudness: RMS per frame.
  Brightness: spectral centroid. Tempo: onset rate.
- `src/sonicheck/score.py`: aligns audio time with data time, then scores rank and linear correlation, normalised
  error, delay, trend direction, month to month detail and drift windows. A failure gets one named reason
  (`REVERSED`, `SATURATION`, `TIME_DRIFT`, `NOT_MONOTONE` and others).
- Calibration: pitch and tempo must equal the declared value. Loudness has one free gain, brightness a free gain and
  offset (the centroid is not the FM index).

Mapping block, in the page:

```json
{ "schema": "sonification-mapping/1",
  "dataset": {"url": "https://gml.noaa.gov/.../co2_mm_mlo.csv", "column": "average", "unit": "ppm"},
  "time": {"duration_s": 60, "audio_start_s": 1, "audio_end_s": 59, "map": "index-linear"},
  "render": {"sample_rate": 48000, "start_selector": "#start"},
  "channels": [{"id": "co2-pitch", "dimension": "pitch", "audio_param": "OscillatorNode.frequency",
                "data_range": [310, 435], "output_range": [220, 880], "unit": "Hz",
                "scale": "log", "polarity": "positive"}] }
```

The block is the claim under test. The checker never takes it as proof of what the sound does.

## Run it

Needs `uv` and Python 3.12.

```bash
uv sync --locked
uv run playwright install chromium
uv run pytest -q                                   # unit and browser tests
uv run sonicheck check pages/co2_pitch_ok.html pages/co2_pitch_BROKEN_reversed.html --out out/
uv run python scripts/run_all.py                   # the twelve test pages
uv run python scripts/run_llm_pages.py             # the five model-written pages (3 to 5 minutes)
```

Exit status 1 means at least one channel failed. To check your own page, add the mapping block or pass
`--mapping file.json`. Rendering is deterministic on one machine, not across machines (file hashes differ between
Linux and macOS), so the committed `results/` hashes will differ after a rerun.

## Results

### Twelve test pages (`pages/`, results in `results/`)

Three correct pages and nine with one planted fault each (reversed polarity, clipped range, time offset, time
stretch, linear instead of log steps, wrong data column, pitch driven through gain instead of frequency, constant FM index, reversed tempo). Every page
gets the verdict and reason listed in `src/sonicheck/expected_outcomes.py`; `run_all.py` exits 1 on a difference.
This checks the build. It is not a blind test: some thresholds and the order of reasons were set after a first look
at these pages.

### Pages a model wrote (`llm_pages/`, results in `results/llm_pages/summary.csv`)

`scripts/generate_llm_pages.py` asked `claude-sonnet-5-5` once per page, with no tools, for a sonification page.
Nothing was rerun or picked. Each `*.run.json` records model, UTC time, command and the SHA-256 of prompt and reply.
The raw replies (they hold chat text around the code) are not in this repo; `*.html` is the first html block of each.

- `block_1` to `block_3`: Chafe's workshop prompt (quoted from https://chrischafe.net/llm-assisted-sonification-webapps/,
  CC BY-NC 3.0) plus two additions of ours: declare the mapping in a block, and schedule every change up front on
  the audio clock so the page can be rendered offline (`prompts/workshop_prompt_with_mapping_block.txt`).
- `original_1`, `original_2`: his prompt only (`prompts/workshop_prompt_original.txt`). These pages declare nothing, so
  the repo authors wrote a mapping for each from its code (`llm_pages/original_*.mapping.json`). That mapping is our
  reading of the page, not the page's claim.

| pages | dimension | result |
|---|---|---|
| block_1 to block_3 | loudness, FM depth | all 6 channels PASS (rank corr 0.9991 to 1.0000) |
| block_1 to block_3, loudness mapping declared backwards (control) | loudness | all 3 FAIL `REVERSED` (rank corr -0.9996 to -1.0000) |
| original_1 | loudness | FAIL `NOT_MONOTONE` (rank corr 0.992) |
| original_1 | FM depth | FAIL `SATURATION` (rank corr 0.536) |
| original_2 | loudness | PASS (rank corr 0.998) |
| original_2 | FM depth | FAIL `NOT_MONOTONE` (rank corr 0.995) |

For both `original_*` pages the gain values the page schedules follow the declared mapping exactly (nrmse 0.000), so
the failed channels are not shown faults of the pages. For FM depth the spectral centroid barely moves at small FM
index, so it is a weak stand-in for the depth. We have not found the cause of the loudness failure. Read those four
rows as "the checker is not yet reliable on timer-driven pages", not as findings about the model.

One more point from the scheduled-values check (it reads the code, not the sound): `block_1` schedules its values
0.05 s after the audio start it declares (nrmse 0.007 against a limit of 0.005). The sound check passes it because
its delay tolerance is 0.15 s.

### Changes made after seeing these pages

So none of this is a blind test.

1. The render waited for a `#status` element that the prompt never asks for. Now it starts when the page says so, or
   1.5 s after the page has requested its dataset.
2. The virtual clock timed a `setTimeout` set mid-run from time 0 instead of from the audio time when it was set.
3. Prose after the name in `audio_param` (for example `GainNode.gain (modGain, drives ...)`) is dropped.
4. An optional `node` per channel (`"GainNode#2"`) lets the scheduled-values check tell two GainNodes apart.

Each change has a test in `tests/`.

## Limits

- Five model-written pages, one model, one prompt wording, one day. Three of them declared a mapping because we asked.
- Brightness through the spectral centroid is a weak measurement (free gain and offset, and the centroid is not
  linear in the FM index).
- The checker has not been compared with a listening test.
- The twelve test pages are test fixtures, not workshop output. They check the build, not real use.
- Mauna Loa is the only data set so far.

Licence: MIT. Prompt text quoted from Chris Chafe's page is under CC BY-NC 3.0; NOAA data terms are in
`data/noaa_gml/README.md`.
