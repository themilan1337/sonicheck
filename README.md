# sonicheck: does a generated sonification page still follow its data?

> **Update 2026-12-11: the two failures of 9 Nov (FM depth, loudness) and tests.** The sections below are written to
> match this block. What changed, in short: FM depth is now read by fitting an FM spectrum (not by the spectral
> centroid), and the loudness failure is in the sound itself when a page's carrier and modulator share a frequency.
>
> 1. **Tests.** `tests/test_measurements_ground_truth.py` (110 tests) and `tests/test_fm_depth_dimension.py` (13) run
>    every measurement on synthetic signals with a known answer (pitch, RMS and peak loudness, FM carrier, FM depth,
>    tempo; noise, silence, short input, a wrong declaration). `uv run pytest -q`: 239 tests, all passed (30 of them
>    need headless Chromium; `uv run pytest -q -m "not browser"` runs the other 209). The 9 Nov commit had 102.
>    The findings note counts 249: ten tests that cover a local trial and our own drafts are not part of this
>    repository.
>    Findings from writing them: pYIN reports on a 10-cent grid; the first FM-depth fit passed its own tests and read
>    22 % low on a tone made by integrating the frequency (a constant carrier phase offset matters for whole-number
>    carrier : modulator ratios), so the fit now estimates that phase and the tests build FM tones both ways.
> 2. **FM depth failure: our measurement.** The spectral centroid is not the FM depth. New dimension `fm_depth` (peak
>    deviation in Hz, absolute calibration): with `carrier_hz` and `modulator_hz` declared on the channel the checker
>    fits a synthetic FM spectrum to each window (analysis by synthesis, exact also where sidebands fold below 0 Hz);
>    without them it uses the spectral standard deviation times the square root of 2 (exact while no sideband folds).
>    New dimension `fm_carrier` (the spectral centroid over three modulation periods; pYIN loses a carrier under a wide
>    vibrato). `brightness` (centroid, free gain and offset) stays for what it is: brightness.
> 3. **Loudness failure: in the sound.** For a carrier and modulator on one frequency the mean power of the FM tone is
>    (1 + J2(2I)) / 2 times the gain squared (Chowning's reflected side frequencies), so the RMS departs from the
>    declared gain by up to about 1.6 dB while the gain follows the data. `scripts/investigate_loudness_fm.py`: the
>    formula predicts the rendered RMS; moving the modulator off the carrier (control) removes the failure.
>    `scripts/loudness_models.py`: BS.1770 K-weighting and Zwicker loudness do not remove it. A loudness channel can now
>    say `"measure": "peak"` (the amplitude envelope per 46 ms frame, which is what the gain sets); RMS stays the default.
> 4. **Rerun** (macOS arm64, 11 Dec 2026): `scripts/run_all.py` (twelve pages, plus the two FM pages with the new
>    measurements, `results/summary_revised.csv`) and `scripts/run_llm_pages.py` (new rows marked "revised" in
>    `results/llm_pages/summary.csv`, next to the rows of 9 Nov). All verdicts of the twelve pages are as intended. The
>    numbers behind the findings are in `results/findings/` (`fm_fit_synthetic.csv`, `fm_depth_original_1.csv`,
>    `loudness_fm.json`, `loudness_models.csv`).
> 5. **Scorer change.** A measured value that spans more than half a seasonal cycle (FM windows on a fast time map) gets
>    no month-to-month detail verdict ("not evaluated") and months are interpolated between values. Test:
>    `test_a_value_that_spans_more_than_half_a_seasonal_cycle_gets_no_detail_verdict`.
>
> Limits that remain: the checker was changed after these pages were seen (a repair, not a blind test); the fit needs
> the carrier and modulator frequency read from the page's code; on the public demo page of Chafe's workshop (a local
> trial, not part of this repository) the FM depth still fails the 12-month trend-direction check because one step is
> about 3 Hz and the measurement scatters by about 8 Hz on a 21 s record; nobody has listened to any of the pages; the
> Zwicker figures assume a playback level (amplitude 1.0 = 100 dB SPL).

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
- `src/sonicheck/extract.py`: one extractor per dimension. Pitch: pYIN (`librosa.pyin`). Loudness: RMS per frame, or the peak
  amplitude per 46 ms frame (`"measure": "peak"`). Brightness: spectral centroid. FM depth (`fm_depth`): a fit of a
  synthetic FM spectrum to each window, in Hz. FM carrier (`fm_carrier`): spectral centroid over three modulation
  periods. Tempo: onset rate.
- `src/sonicheck/score.py`: aligns audio time with data time, then scores rank and linear correlation, normalised
  error, delay, trend direction, month to month detail and drift windows. A failure gets one named reason
  (`REVERSED`, `SATURATION`, `TIME_DRIFT`, `NOT_MONOTONE` and others).
- Calibration: pitch and tempo must equal the declared value. Loudness has one free gain, brightness a free gain and
  offset, FM depth is absolute (Hz). The centroid is brightness, not the FM index.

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
uv run pytest -q                                   # 239 tests; 30 of them need Chromium (-m "not browser" runs 209)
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

Two measurements were used. On 9 Nov FM depth was scored as brightness (spectral centroid, free gain and offset) and
loudness as RMS. On 11 Dec FM depth is the FM fit and loudness is the peak amplitude per frame (rows "revised" in
`results/llm_pages/summary.csv`).

| pages | channel | 9 Nov (centroid, RMS) | 11 Dec (FM fit, peak) |
|---|---|---|---|
| block_1 to block_3 | loudness, FM depth | all 6 channels PASS (rank corr 0.9991 to 1.0000) | all 6 channels PASS (rank corr 0.9995 to 1.0000) |
| block_1 to block_3, loudness mapping declared backwards (control) | loudness | all 3 FAIL `REVERSED` (rank corr -0.9996 to -1.0000) | not rerun |
| original_1 | loudness | FAIL `NOT_MONOTONE` (rank corr 0.992) | PASS (rank corr 0.9985, nrmse 0.025) |
| original_1 | FM depth | FAIL `SATURATION` (rank corr 0.536) | PASS (rank corr 1.0000, nrmse 0.001) |
| original_2 | loudness | PASS (rank corr 0.998) | PASS (rank corr 0.9994, nrmse 0.011) |
| original_2 | FM depth | FAIL `NOT_MONOTONE` (rank corr 0.995) | PASS (rank corr 1.0000, nrmse 0.002) |

For both `original_*` pages the gain values the page schedules follow the declared mapping exactly (nrmse 0.000), so
the failures of 9 Nov were not faults of the pages. They had two different causes:

- FM depth: our measurement. The spectral centroid barely moves at small FM index and is not the depth. The FM fit
  follows the deviation the page schedules (`results/findings/fm_depth_original_1.csv`).
- Loudness: the sound. On both pages the modulator sits on the carrier frequency, so reflected sidebands change the
  mean power with the FM index while the gain stays on the declared curve. The RMS moves against the gain by -1.64 to
  +1.73 dB on original_1 and by -1.10 to +1.32 dB on original_2 (`results/findings/loudness_fm.json`); the formula in
  point 3 above predicts the RMS on original_1 with a largest error of 0.12 dB. With the modulator moved to 311 Hz and nothing else
  changed, the RMS of original_1 passes (rank corr 0.997, nrmse 0.024). The peak-amplitude check passes on both
  pages (rank corr 0.999 each), so the loudness check now uses it; the RMS departure is reported beside it.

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
- Brightness through the spectral centroid is a weak measurement (free gain and offset), and the centroid is not
  linear in the FM index; use `fm_depth` for the FM depth. `fm_depth` needs the carrier and modulator frequencies
  read from the page's code to be exact where sidebands fold.
- Whether the RMS swing from folded sidebands is audible, and whether "loudness" should mean the gain or the level
  a listener hears, is not settled here (RMS, K-weighted and Zwicker loudness gave three answers).
- The checker has not been compared with a listening test.
- The twelve test pages are test fixtures, not workshop output. They check the build, not real use.
- Mauna Loa is the only data set so far.

Licence: MIT. Prompt text quoted from Chris Chafe's page is under CC BY-NC 3.0; NOAA data terms are in
`data/noaa_gml/README.md`.
