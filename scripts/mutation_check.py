"""Check that the offline tests catch two deliberate breakages of the scorer.

    uv run python scripts/mutation_check.py

It copies the folder to a temporary directory, runs the non-browser tests on the unmutated copy
(exit 2 if they do not pass), then applies each mutation to the copy of src/sonicheck/score.py
by exact string, runs the tests again and prints KILLED <name> (a test failed) or SURVIVED <name>.
The tests of this script itself are ignored in the copy, so a kill is always a scorer test.
Exit 1 if any mutation survives. The repository itself is never modified.

Mutations:
  polarity_sign       the signed rank correlation stops using the declared polarity.
  large_error_branch  the LARGE_ERROR reason can no longer be set.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path("src") / "sonicheck" / "score.py"

MUTATIONS = [
    (
        "polarity_sign",
        "rho = spearman(x_raw, d_t) * ch.polarity_sign",
        "rho = spearman(x_raw, d_t)",
    ),
    (
        "large_error_branch",
        '    if not nrmse_ok and not failures:\n        fail("LARGE_ERROR")',
        '    if False:\n        fail("LARGE_ERROR")',
    ),
]


def apply_mutation(text: str, old: str, new: str) -> str:
    """Replace `old` by `new`; raise ValueError unless `old` occurs exactly once."""
    n = text.count(old)
    if n != 1:
        raise ValueError(f"mutation target found {n} times, expected exactly once: {old!r}")
    return text.replace(old, new)


def run_tests(copy: Path) -> tuple[int, str]:
    env = dict(os.environ, PYTHONPATH=str(copy / "src"))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "not browser",
            "-q",
            "-x",
            "-p",
            "no:cacheprovider",
            "--ignore=tests/test_mutation_script.py",
        ],
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout + proc.stderr


def make_copy(dst: Path) -> None:
    ignore = shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "results", "cache")
    shutil.copytree(ROOT, dst, ignore=ignore)


def main() -> int:
    original = (ROOT / TARGET).read_text(encoding="utf-8")
    survived = 0
    with tempfile.TemporaryDirectory(prefix="sonicheck_mut_") as tmp:
        copy = Path(tmp) / "copy"
        make_copy(copy)
        code, out = run_tests(copy)
        if code != 0:
            print("The unmutated copy does not pass its own tests; refusing.\n" + out[-1500:])
            return 2
        print("unmutated copy: tests pass")
        for name, old, new in MUTATIONS:
            (copy / TARGET).write_text(apply_mutation(original, old, new), encoding="utf-8")
            code, out = run_tests(copy)
            failing = [ln.strip() for ln in out.splitlines() if ln.startswith("FAILED")]
            if code == 0:
                survived += 1
                print(f"SURVIVED {name}")
            else:
                print(f"KILLED {name}")
                for ln in failing:
                    print("   ", ln[:150])
        (copy / TARGET).write_text(original, encoding="utf-8")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
