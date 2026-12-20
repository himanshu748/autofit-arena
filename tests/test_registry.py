import json
from pathlib import Path

import pytest

from autofit_arena.core import ExperimentSpec
from autofit_arena.registry import select

ROOT = Path(__file__).resolve().parents[1]


def session():
    return [
        json.loads(line) for line in (ROOT / "results/experiments.jsonl").read_text().splitlines()
    ]


def test_session_choices_and_serialization():
    rows = session()
    r = select(rows)
    assert ExperimentSpec.model_validate(r["configuration"]).balance_probabilities
    assert r["configuration"]["name"] == "balance_probs"
    assert select(rows, "roc_auc")["configuration"]["name"] == "numeric_interactions_balanced"
    assert select(rows, "accuracy")["decision"] == "hold"
    assert select(rows, seconds=4)["decision"] == "hold"
    assert select(rows, minimum_gain=0.062)["decision"] == "hold"
    assert r["audit"][-1]["reasons"] == ["failed run"]
    json.dumps(r, allow_nan=False)


def test_reject_invalid_session():
    rows = session()
    with pytest.raises(ValueError):
        select(rows + rows[:1])
    rows[1]["accuracy"] = float("nan")
    with pytest.raises(ValueError):
        select(rows)
