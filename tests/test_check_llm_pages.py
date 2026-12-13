import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_llm_pages.py"

BLOCK = '<script type="application/json" id="sonification-mapping">{}</script>'
FILLED = """# Provenance
Name: Test Person
Model name and version, exactly as the LLM service shows it: Fake Model 9.1
Date: 2026-01-01
- `a.html`: prompt file
"""


def load():
    spec = importlib.util.spec_from_file_location("check_llm_pages", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_report(page, out, wav_dir=None, mapping_path=None):
    return {
        "page": page.stem,
        "channels": [
            {"dimension": "pitch", "passed": True, "primary_reason": None},
            {"dimension": "loudness", "passed": False, "primary_reason": "WEAK_TRACKING"},
        ],
    }


def test_refuses_when_provenance_is_missing(tmp_path, capsys):
    m = load()
    (tmp_path / "a.html").write_text(BLOCK)
    assert m.run(tmp_path, tmp_path / "out") == 2
    assert "PROVENANCE.md" in capsys.readouterr().out


def test_refuses_when_fill_markers_remain(tmp_path, capsys, monkeypatch):
    m = load()
    monkeypatch.setattr(m, "check_one", lambda *a, **k: pytest.fail("must not run"))
    (tmp_path / "a.html").write_text(BLOCK)
    (tmp_path / "PROVENANCE.md").write_text(FILLED + "Notes: [FILL: what I noticed]\n")
    assert m.run(tmp_path, tmp_path / "out") == 2
    assert "[FILL" in capsys.readouterr().out


def test_page_without_mapping_block_is_reported_not_checkable(tmp_path, monkeypatch):
    m = load()
    monkeypatch.setattr(m, "check_one", fake_report)
    (tmp_path / "PROVENANCE.md").write_text(FILLED)
    (tmp_path / "a.html").write_text(BLOCK)
    (tmp_path / "b.html").write_text("<html>no block here</html>")
    out = tmp_path / "out"
    assert m.run(tmp_path, out) == 0
    text = (out / "summary.csv").read_text()
    assert "NOT_CHECKABLE: no mapping block" in text
    rows = [ln for ln in text.splitlines() if ln.startswith("b,")]
    assert len(rows) == 1


def test_csv_has_one_row_per_channel_and_names_the_source(tmp_path, monkeypatch, capsys):
    m = load()
    monkeypatch.setattr(m, "check_one", fake_report)
    (tmp_path / "PROVENANCE.md").write_text(FILLED)
    (tmp_path / "a.html").write_text(BLOCK)
    out = tmp_path / "out"
    assert m.run(tmp_path, out) == 0
    import csv

    rows = list(csv.DictReader((out / "summary.csv").open()))
    assert [(r["page"], r["dimension"], r["verdict"]) for r in rows] == [
        ("a", "pitch", "PASS"),
        ("a", "loudness", "FAIL"),
    ]
    assert all(r["provenance"] == "Fake Model 9.1" for r in rows)
    assert rows[1]["primary_reason"] == "WEAK_TRACKING"
    assert "1 pages, 1 with a mapping block, 1 channels passed" in capsys.readouterr().out
    json.dumps(rows)


def test_fewer_than_three_pages_prints_a_warning_and_three_does_not(tmp_path, monkeypatch, capsys):
    m = load()
    monkeypatch.setattr(m, "check_one", fake_report)
    (tmp_path / "PROVENANCE.md").write_text(FILLED)
    (tmp_path / "a.html").write_text(BLOCK)
    assert m.run(tmp_path, tmp_path / "out") == 0
    assert "fewer than 3 pages: not enough for the README/EMAIL sentence" in capsys.readouterr().out
    (tmp_path / "b.html").write_text(BLOCK)
    (tmp_path / "c.html").write_text(BLOCK)
    assert m.run(tmp_path, tmp_path / "out") == 0
    assert "fewer than 3 pages" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "old, new, word",
    [
        ("Name: Test Person", "Name: ", "Name"),
        ("Name: Test Person", "Name: your full name, written by you", "Name"),
        ("Fake Model 9.1", "model name and version", "Model name"),
        ("Fake Model 9.1", "", "Model name"),
        ("Date: 2026-01-01", "Date: ", "Date"),
        ("Date: 2026-01-01", "Date: YYYY-MM-DD", "Date"),
        ("Date: 2026-01-01", "Date: last week", "Date"),
    ],
)
def test_refuses_empty_or_template_fields(tmp_path, capsys, monkeypatch, old, new, word):
    m = load()
    monkeypatch.setattr(m, "check_one", lambda *a, **k: pytest.fail("must not run"))
    (tmp_path / "a.html").write_text(BLOCK)
    (tmp_path / "PROVENANCE.md").write_text(FILLED.replace(old, new))
    assert m.run(tmp_path, tmp_path / "out") == 2
    assert word in capsys.readouterr().out
    assert not (tmp_path / "out" / "summary.csv").exists()


def test_shortfall_is_written_into_the_csv(tmp_path, monkeypatch):
    import csv

    m = load()
    monkeypatch.setattr(m, "check_one", fake_report)
    (tmp_path / "PROVENANCE.md").write_text(FILLED)
    (tmp_path / "a.html").write_text(BLOCK)
    out = tmp_path / "out"
    assert m.run(tmp_path, out) == 0
    rows = list(csv.DictReader((out / "summary.csv").open()))
    assert rows and all("SHORTFALL: 1 page(s), fewer than 3" in r["note"] for r in rows)
    (tmp_path / "b.html").write_text(BLOCK)
    (tmp_path / "c.html").write_text(BLOCK)
    assert m.run(tmp_path, out) == 0
    rows = list(csv.DictReader((out / "summary.csv").open()))
    assert all(r["note"] == "" for r in rows)


def test_zero_pages_writes_one_marked_row(tmp_path):
    import csv

    m = load()
    (tmp_path / "PROVENANCE.md").write_text(FILLED)
    out = tmp_path / "out"
    assert m.run(tmp_path, out) == 0
    rows = list(csv.DictReader((out / "summary.csv").open()))
    assert [r["verdict"] for r in rows] == ["NO_PAGES"]
    assert "SHORTFALL" in rows[0]["note"]
