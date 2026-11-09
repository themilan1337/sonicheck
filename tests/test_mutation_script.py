import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mutation_check.py"


def load():
    spec = importlib.util.spec_from_file_location("mutation_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mutation_refuses_when_the_target_text_is_gone():
    mc = load()
    with pytest.raises(ValueError):
        mc.apply_mutation("a = 1\n", "b = 2", "b = 3")
    with pytest.raises(ValueError):
        mc.apply_mutation("x = 1\nx = 1\n", "x = 1", "x = 2")


def test_mutation_applies_exactly_once():
    mc = load()
    assert mc.apply_mutation("a = 1\nb = 2\n", "b = 2", "b = 3") == "a = 1\nb = 3\n"


def test_declared_mutations_match_the_current_scorer():
    mc = load()
    text = (SCRIPT.parents[1] / "src" / "sonicheck" / "score.py").read_text(encoding="utf-8")
    for _name, old, new in mc.MUTATIONS:
        assert mc.apply_mutation(text, old, new) != text
