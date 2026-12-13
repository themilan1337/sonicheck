# Provenance of the pages in this folder (filled in by the person who ran the model)

Copy this file to `pages_llm/PROVENANCE.md` and replace every square-bracket marker that
starts with the word FILL with the real answer. Nothing here is pre-filled on purpose: the
script `scripts/check_llm_pages.py` refuses to run while any such marker is left, so the
record cannot be faked by anyone else.

## Who ran the LLM

Name: [FILL: your full name, written by you]

## Model and date

Model name and version, exactly as the LLM service shows it: [FILL: model name and version]

Date of the runs (YYYY-MM-DD): [FILL: date]

## Prompt used, one line per page

Use the file name of the prompt: `prompts/workshop_prompt_with_mapping_block.txt`, or write
"Chafe's original prompt, without the mapping block" (then a sidecar `<stem>.mapping.json`
next to the page is needed, otherwise the page is reported as not checkable).

- `page_1.html`: [FILL: prompt file or description]
- `page_2.html`: [FILL: prompt file or description]
- `page_3.html`: [FILL: prompt file or description]

(Add one line per extra page. Rename the lines to the real file names in `pages_llm/`.)

## What I noticed

[FILL: anything odd while saving the pages, for example a page that needed a second try; write "nothing" if so]
