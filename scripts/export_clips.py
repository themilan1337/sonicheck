"""Two short clips for the findings note: the same page with the modulator on the carrier and off it.

    uv run python scripts/export_clips.py

Renders llm_pages/original_1.html as it is (carrier and modulator both 220 Hz) and with the modulator
at 311 Hz (the control of scripts/investigate_loudness_fm.py), cuts 66 s to 78 s (where the RMS of the
first departs most from the declared gain), fades 20 ms at both ends and writes mono MP3 files to
../findings-note/audio/. The gain curve is the same in both; only the modulator frequency differs.
Needs headless Chromium and ffmpeg. Nobody has judged by ear whether the difference is audible.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from investigate_loudness_fm import CONTROLS, PAGES  # noqa: E402

from sonicheck.render import render_page  # noqa: E402

OUT = ROOT.parent / "findings-note" / "audio"
START_S, END_S = 66.0, 78.0


def clip(page: Path, name: str, tmp: Path) -> None:
    r = render_page(page, PAGES / "original_1.mapping.json")
    y = r.audio[int(START_S * r.sample_rate) : int(END_S * r.sample_rate)].astype(np.float32)
    fade = int(0.02 * r.sample_rate)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    wav = tmp / f"{name}.wav"
    sf.write(wav, y, r.sample_rate, subtype="PCM_16")
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav),
            "-ac",
            "1",
            "-b:a",
            "96k",
            str(OUT / f"{name}.mp3"),
        ],
        check=True,
    )
    print(f"{name}: peak {np.max(np.abs(y)):.3f}, rms {np.sqrt(np.mean(y.astype(float) ** 2)):.4f}")


def main() -> int:
    old, new = CONTROLS["original_1"]
    html = (PAGES / "original_1.html").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        control = tmp / "control.html"
        control.write_text(html.replace(old, new), encoding="utf-8")
        clip(PAGES / "original_1.html", "modulator-220-hz", tmp)
        clip(control, "modulator-311-hz", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
