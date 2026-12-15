import pandas as pd

from autofit_arena import ExperimentSpec, apply_transform, extract_json


def test_extract_json_with_prose():
    assert extract_json('before {"name":"x_test","description":"d"} after')["name"] == "x_test"


def test_drop_ids_transform():
    frame = pd.DataFrame({"customerID": ["a", "b", "c"], "x": [1, 2, 3]})
    assert "customerID" not in apply_transform(frame, "drop_ids").columns


def test_spec_validation():
    spec = ExperimentSpec(name="abc", description="test")
    assert spec.n_estimators == 4
