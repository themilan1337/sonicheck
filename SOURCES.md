# Sources

Verification date for everything below: 2026-10-16. "Verified" means read on the primary page itself, not only in a search result or an index summary.

## 1. Chafe's page and talk (what the workshop workflow is)

**Page:** https://chrischafe.net/llm-assisted-sonification-webapps/ ("LLM-Assisted Sonification Webapps").
Found by a web search (query: "Chris Chafe LLM-assisted sonification webapps workshop CCRMA 2026"), then
fetched with `curl` (44 788 bytes, HTTP 200) and read as text. Verified on the primary page:

- The page says: "This webapp was coded with LLM assistance." and "Video keynote address to the Third Summit on
  Music Intelligence". It says the video "demonstrates a workflow I've been using in workshops for scientists and
  musicians interested in creating their own sonifications."
- The workshop prompt, quoted from the page: "Provide as an artifact a standalone all-in-one HTML plus JavaScript
  page that uses the web audio API running at 48 kHz to sonify the entire time series of the global CO2 data record
  collected from the Mauna Loa Observatory. Download the data direct from the NOAA site. Use a simple continuous FM
  tone updating its frequency modulation index and amplitude with the downloaded time series for smoothness. These
  updates should call exponentialRampToValueAtTime(). Include a start-stop button that starts playback from the
  beginning through the end of the data or stops the sound and resets playback to the start of the data. Provide a
  slider that adjusts update rate between 50 milliseconds and 1 millisecond and applies the changes in real time while
  playing. Provide a responsive visual graph of the data".
- The page names the talk "Listening to Data: Creating Custom Computer Music Webapps for Music and Science through
  Data Sonification, Third Summit on Musical Intelligence, Central Conservatory of Music, Apr-2026" and says the demo
  and video were first presented there on 25-26 April 2026.
- The page does **not** say how participants check that the sound follows the data. The keynote video
  (https://ccrma.stanford.edu/~cc/sonify/ChrisChafeCCOM.mp4) was not watched (no way to do it here), so what it says
  about checking is **not verified**.
- Licence line on the page: "Creative Commons Attribution-Noncommercial 3.0 United States License". We therefore
  quote the prompt (short, attributed) and do not copy or commit his page code.

**His live demo:** https://ccrma.stanford.edu/~cc/sonify/co2Demo.html (`curl`, 16 923 bytes, HTTP 200, read for
understanding only, kept in the git-ignored scratch area, not committed). Facts read from its source on 2026-10-16:
the page text says "Higher CO₂ levels produce both higher pitch and increased modulation depth"; the code comment says
"Map CO2 (roughly 310-430 ppm) to frequency (200-800 Hz)" and sets `carrierFreq = 200 + clampedNorm * 600`,
`modulationIndex = clampedNorm * 200`, `amplitude = 0.2 + clampedNorm * 0.2`; updates use `linearRampToValueAtTime`
inside a `setInterval` loop (25 ms by default); it fetches the NOAA `.txt` file. So the published page maps CO2 to
three dimensions (pitch, modulation depth, amplitude) while the quoted prompt names two (modulation index and
amplitude), the mapping is stated only in prose and a code comment, and the page schedules from `setInterval`
(`currentTime`), which an offline render cannot run without a virtual clock (see README, Limitations).
This is what we found on the page as served today; it may differ from the version shown in the April talk.

**Other CCRMA pages used for context (verified in search snippets only, not needed for the build):**
https://ccrma.stanford.edu/courses/220a/ (course uses LLM models and web apps, data sonification among topics).

## 2. Data: NOAA GML Mauna Loa monthly CO2

- File: https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv, downloaded 2026-10-16 with `curl` (HTTP 200,
  38 776 bytes). The file's own header says "File Creation: Fri Oct 9 2026", 823 monthly rows, March 1958 to
  September 2026 (computed in `tests/test_mapping_and_data.py`). SHA-256 in `results/data_sha256.txt`.
- Use terms, verified on the primary pages:
  - File header: "These data are made freely available to the public and the scientific community in the belief
    that their wide dissemination will lead to greater understanding and new scientific insights. To ensure that GML
    receives fair credit for their work please include relevant citation text in publications."
  - https://gml.noaa.gov/ccgg/trends/data.html, "How to reference content from this page": "Dr. Xin Lan, NOAA/GML
    (gml.noaa.gov/ccgg/trends/) and Dr. Ralph Keeling, Scripps Institution of Oceanography (scrippsco2.ucsd.edu/)."
    The first summary of this page was ambiguous about the citation; a direct `curl` of the page and a text
    search confirmed the sentence above.
  - https://gml.noaa.gov/about/disclaimer.html: information on NOAA servers is "in the public domain, unless
    specifically annotated otherwise"; do not imply NOAA endorsement; data "may be reformatted from their original form,
    but not altered as to the informational content"; suggested acknowledgment "Data/Image provided by NOAA Global
    Monitoring Laboratory, Boulder, Colorado, USA (https://gml.noaa.gov)".
  - Data before April 1974 are from C. D. Keeling (Scripps), per the file header.
- Decision: the file is 38 KB and the terms allow reuse with citation, so the full file is committed unchanged at
  `data/noaa_gml/co2_mm_mlo.csv` with its header. The test pages never touch NOAA: the renderer answers the page's NOAA
  request from this file.

## 3. Methods and libraries

| Source | Used for | Verification |
|---|---|---|
| Mauch and Dixon (2014), "pYIN: A fundamental frequency estimator using probabilistic threshold distributions", ICASSP, pp. 659-663, DOI 10.1109/icassp.2014.6853678 | pitch extraction | OpenAlex `get_work` (authors Matthias Mauch and Simon Dixon, abstract read); the algorithm is called through librosa |
| McFee et al. (2015), "librosa: Audio and Music Signal Analysis in Python", Proc. SciPy, DOI 10.25080/majora-7b98e3ed-003 | `librosa.pyin`, `feature.rms`, `feature.spectral_centroid`, `onset.onset_detect`, `stft` | OpenAlex `search_works`; API checked with context7 (`npx ctx7@latest docs /librosa/librosa ...`): `pyin(y, *, fmin, fmax, sr, frame_length, hop_length, ..., fill_na)` returns `(f0, voiced_flag, voiced_probs)`; `feature.rms` replaced `rmse` in 0.6.3 |
| Playwright for Python (pinned 1.56.0 with the preinstalled Chromium 141 build 1194) | headless rendering, request interception, init script | API checked with context7 (`/microsoft/playwright-python`: `context.route` + `route.fulfill`, `add_init_script`, `page.evaluate`); browser launched from `/opt/pw-browsers`, `playwright install` never run |
| Playwright, on a Mac | the browser is not preinstalled | run `uv run playwright install chromium` once; `/opt/pw-browsers` is only the build sandbox. Launch error API checked with context7 on 2026-10-18 (`npx ctx7@latest docs /microsoft/playwright-python`): `playwright.sync_api.Error`, message "Executable doesn't exist", launch option `executable_path` (`src/sonicheck/render.py`, `_launch`) |
| SciPy `scipy.ndimage.median_filter(input, size, mode)` and `binary_dilation` | the outlier-frame filter in `src/sonicheck/score.py` | checked with context7 on 2026-10-18 (`npx ctx7@latest library scipy ...`, `docs /scipy/scipy`); the docs do not define the filter for NaN, so non-finite values are filled with the median first |
| Web Audio API `OfflineAudioContext` | deterministic rendering | used and observed: two renders of the same page give identical samples (SHA-256 equal, `results/determinism.json`, `tests/test_render_browser.py`) |

## 4. Sonification literature (background for the design; none of it is used as a number)

| Work | Claim we rely on | Verified how |
|---|---|---|
| Dubus and Bresin (2013), "A Systematic Review of Mapping Strategies for the Sonification of Physical Quantities", PLoS ONE 8(12): e82491, DOI 10.1371/journal.pone.0082491 | pitch is by far the most used auditory dimension in sonification, and "a proper evaluation of sonification mappings is performed only in a marginal proportion of publications" (abstract) | abstract read on https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0082491 (page read) and in OpenAlex |
| Walker (2002), "Magnitude estimation of conceptual data dimensions for use in sonification", J. Exp. Psychol.: Applied 8(4): 211-221, DOI 10.1037//1076-898X.8.4.211 (the double slash is the registered form) | "polarity and scaling preference depended on the conceptual data dimension" (abstract), the reason the checker reads the declared polarity and scale instead of assuming them | abstract read via Europe PMC REST (PMID 12570096) and OpenAlex; the PubMed front end could not be read |
| Hermann (2008), "Taxonomy and definitions for sonification and auditory display", Proc. 14th ICAD, Paris, 24-27 June 2008 | definition of sonification used as background: sound that reflects the data, by a systematic transformation, reproducible for the same data (conditions C1 to C3) | verified 2026-10-18 on the primary page https://www.icad.org/Proceedings/2008/Hermann2008.pdf (page read: title, author Thomas Hermann, ICAD 2008 header; the text of the PDF, saved by the fetch and read with `pdftotext`, holds "(C2) The transformation is systematic" and "(C3) The sonification is reproducible"). Lead: a web search (2026-10-18) returned the same PDF and a Semantic Scholar record https://www.semanticscholar.org/paper/c9c4ea9e65982c8b91fc85f266e724c3064ebc88 . OpenAlex `resolve_references` on the title found no similar title (match none), so OpenAlex is not a source for this entry; refchecker matched it on Semantic Scholar. Cited as background only |

OpenAlex searches for "sonification evaluation data fidelity mapping validation" and for "sonification of climate data
CO2 Mauna Loa" returned no usable results; the keyword search "sonification evaluation" returned mostly unrelated
chemistry hits (sonication), so only the records above were kept. We did not find a published tool that checks, from the
rendered audio, that a generated sonification page follows its data; absence of evidence from three searches, not a claim
that none exists.

Search answers were used as leads only. One of them mixed up Walker's 2002 and 2005 papers, so the DOI and the claim
were re-checked on Europe PMC and OpenAlex as above.

Known gaps, stated plainly (2026-10-18): the cause of the 2-sample click seen on macOS arm64 inside Chromium is not isolated; the
filter in the scorer makes the verdict robust to it. In a local trial on the public demo page named in the thread, the
report's `drift_windows` list was empty although the pitch residual passed 10 % of the pitch range at the end of the record, so the
window rule did not flag where the drift sits. That trial is not part of this repository.

Apify was not needed (no scraping at scale).

## 5. refchecker

Command: `academic-refchecker --paper refs.bib --report-format json` (rerun 2026-10-18; the report files are not part of this repository). The reference list is `refs.bib` (5 entries). Result: 5 references processed, 0 errors, 1 warning, 0 unverified
(all five matched on Semantic Scholar, including Hermann 2008). The one warning: librosa, venue written "Python in Science
Conference" in our file and "SciPy" in the database; it is the SciPy 2015 conference proceedings. The Walker entry uses the
double-slash DOI form that is the registered one (`10.1037//1076-898x.8.4.211`). A sixth entry, "Sonification Report: Status of
the Field and Research Agenda" (Kramer et al.), was dropped on 2026-10-16: refchecker found a different author list and year on
Semantic Scholar, and nothing in the build depends on it. refchecker confirms that a paper exists, not that it says what we claim;
each claim is checked on the paper's own page or abstract in section 4.

## 8. Sources added on 2026-12-11 (the two failures: FM depth and loudness)

Found by web search (queries: the Chowning title and journal; "ITU-R BS.1770-4 algorithms to measure audio
programme loudness"; "MoSQITo loudness_zwst ISO 532-1"). Each source below was then read on its primary page.

| Source | Used for | Verified how |
|---|---|---|
| Chowning, J. M. (1973), "The synthesis of complex audio spectra by means of frequency modulation", Journal of the Audio Engineering Society 21(7), 526-534. https://ccrma.stanford.edu/sites/default/files/user/jc/fm_synthesis_paper.pdf | Sidebands that fall below 0 Hz reflect around 0 Hz and mix with the positive ones; the carrier to modulator ratio of one as the "simple but very useful example" (section "Reflected side frequencies"); the Bessel-function side-frequency amplitudes J_n(I) | The PDF was downloaded and its text extracted (`pymupdf`); the section and the sentences were read. The CCRMA publication record names the single author (J. Chowning) and the journal. |
| ITU-R BS.1770, "Algorithms to measure audio programme loudness and true-peak audio level". https://www.itu.int/rec/R-REC-BS.1770 | K-weighting (a shelving pre-filter and a high-pass filter, coefficients for 48 kHz), loudness = -0.691 + 10 log10(mean square of the K-weighted signal), the 400 ms gating blocks we do not use | The ITU page lists BS.1770-5 (11/2023) as in force and BS.1770-4 (10/2015) as superseded; the text of BS.1770-4 (Annex 1, Tables 1 and 2) was read for the formula and the coefficients, which `scripts/loudness_models.py` uses. |
| MoSQITo manual, `loudness_zwst` (Zwicker loudness of a stationary signal, ISO 532-1:2017). https://mosqito.readthedocs.io/en/latest/source/reference/mosqito.sq_metrics.loudness.loudness_zwst.loudness_zwst.html | The Zwicker loudness model used in `scripts/loudness_models.py` (input in pascals, 48 kHz or more) | The manual page was fetched and read. The ISO page (https://www.iso.org/standard/63077.html) answered HTTP 403, so the standard itself was not read; we rely on the manual's statement of which standard it implements. Zwicker and Fastl (1991) is the manual's own reference for the program. |
| Mauch and Dixon (2014), pYIN | The 10-cent pitch grid of the pitch measurement (a test finding) | As in section 4 above; the grid is librosa's default (`resolution=0.1` semitone), seen in the output of `tests/test_measurements_ground_truth.py`. |

Facts we derived and checked by experiment, not taken from a source: for a carrier and modulator on the same
frequency the mean power of an FM tone is (1 + J2(2I)) / 2 times the square of the gain (the Jacobi-Anger expansion;
`tests/test_measurements_ground_truth.py::test_rms_of_harmonic_fm_changes_with_the_index_as_bessel_theory_says`, and
`scripts/investigate_loudness_fm.py` on the rendered pages); the spectral standard deviation of an unfolded FM tone is
the peak deviation divided by the square root of 2 (the variance of its instantaneous frequency).
