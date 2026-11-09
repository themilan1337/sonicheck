"""Ask a Claude model (local Claude Code CLI, headless, no tools) for sonification pages and save every raw reply.

    uv run python scripts/generate_llm_pages.py --model claude-sonnet-5-5 --runs block:3 original:2

No API key and no paid API call: this uses the logged-in `claude` CLI. Output goes to llm_pages/<prompt>_<n>.raw.txt
(the reply exactly as returned), llm_pages/<prompt>_<n>.html (the first html code block of the reply, or the whole
reply if it starts with <!DOCTYPE), and llm_pages/<prompt>_<n>.run.json (model, date, command, prompt file, sha256s).
It never edits a page. Run it from the checker folder.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    "block": ROOT / "prompts" / "workshop_prompt_with_mapping_block.txt",
    "original": ROOT / "prompts" / "workshop_prompt_original.txt",
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extract_html(reply: str) -> str | None:
    m = re.search(r"```(?:html|HTML)?\s*\n(.*?)```", reply, flags=re.S)
    if m and "<" in m.group(1):
        return m.group(1).strip() + "\n"
    if reply.lstrip().lower().startswith(("<!doctype", "<html")):
        return reply.strip() + "\n"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--runs", nargs="+", default=["block:3", "original:2"], help="prompt:count")
    ap.add_argument("--out", type=Path, default=ROOT / "llm_pages")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.runs:
        name, n = spec.split(":")
        prompt = PROMPTS[name].read_bytes()
        for i in range(1, int(n) + 1):
            stem = f"{name}_{i}"
            cmd = [
                "claude",
                "-p",
                "--model",
                args.model,
                "--tools",
                "",
                "--output-format",
                "text",
                "--no-session-persistence",
                "--disable-slash-commands",
            ]
            with tempfile.TemporaryDirectory() as cwd:  # neutral folder: no project instructions
                p = subprocess.run(
                    cmd, input=prompt, capture_output=True, cwd=cwd, timeout=args.timeout
                )
            reply = p.stdout.decode("utf-8", "replace")
            (args.out / f"{stem}.raw.txt").write_text(reply, encoding="utf-8")
            html = extract_html(reply)
            if html:
                (args.out / f"{stem}.html").write_text(html, encoding="utf-8")
            meta = {
                "model_requested": args.model,
                "date_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "command": " ".join(cmd) + " < " + PROMPTS[name].name,
                "prompt_file": str(PROMPTS[name].relative_to(ROOT)),
                "prompt_sha256": sha(prompt),
                "raw_sha256": sha(reply.encode()),
                "html_saved": bool(html),
                "exit_code": p.returncode,
                "stderr_head": p.stderr.decode("utf-8", "replace")[:300],
            }
            (args.out / f"{stem}.run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                stem,
                "exit",
                p.returncode,
                "html" if html else "NO HTML",
                len(reply),
                "chars",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
