"""Phase 2: ML tool tests (no Docker, no LLM)."""
import json

import pytest

from src import config
from src.tools import ml_tool

CSV = config.DATA_DIR / "raw" / "student-mat.csv"
VALID = {"studytime": 2, "failures": 0, "absences": 4, "G1": 11, "G2": 12}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    metrics = ml_tool.train_model(CSV, path)
    return path, metrics


def test_training_saves_artifacts_and_beats_baseline(trained):
    path, metrics = trained
    assert path.exists() and (path.parent / "metrics.json").exists()
    json.loads((path.parent / "metrics.json").read_text())
    res = metrics["results"]
    assert res["random_forest"]["rmse"] < res["mean_baseline"]["rmse"]
    assert res["random_forest"]["r2"] > 0.5


def test_valid_prediction(trained):
    r = ml_tool.predict_performance(VALID, trained[0])
    assert r["status"] == "ok" and r["error"] is None
    d = r["data"]
    assert 0 <= d["predicted_final_grade"] <= 20
    assert "PREDICTION" in d["label"]
    assert d["inputs_used"]["G2"] == 12.0


def test_prediction_tracks_prior_grades(trained):
    hi = ml_tool.predict_performance({**VALID, "G1": 18, "G2": 18}, trained[0])
    lo = ml_tool.predict_performance({**VALID, "G1": 5, "G2": 5}, trained[0])
    assert hi["data"]["predicted_final_grade"] > lo["data"]["predicted_final_grade"]


def test_optional_fields_and_string_numbers(trained):
    r = ml_tool.predict_performance(
        {**VALID, "G1": "11", "higher": "YES", "internet": "no", "age": 17}, trained[0])
    assert r["status"] == "ok"


def test_missing_required_fields(trained):
    r = ml_tool.predict_performance({"G1": 10}, trained[0])
    assert r["status"] == "error" and r["error"].startswith("missing_fields")
    assert "G2" in r["error"]


@pytest.mark.parametrize("bad", [
    {"G1": 25}, {"studytime": 0}, {"absences": -1}, {"G2": "abc"},
    {"G1": True}, {"higher": "maybe"}, {"G1": float("nan")},
])
def test_invalid_values(trained, bad):
    r = ml_tool.predict_performance({**VALID, **bad}, trained[0])
    assert r["status"] == "error" and r["error"].startswith("invalid_values")


def test_unknown_field_and_non_dict(trained):
    assert ml_tool.predict_performance({**VALID, "iq": 120}, trained[0])["error"].startswith("unknown_fields")
    assert ml_tool.predict_performance("nope", trained[0])["error"].startswith("invalid_input")


def test_model_not_trained(tmp_path):
    r = ml_tool.predict_performance(VALID, tmp_path / "missing.joblib")
    assert r["status"] == "error" and r["error"].startswith("model_not_trained")


def test_corrupt_model_file(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_text("not a model")
    r = ml_tool.predict_performance(VALID, bad)
    assert r["status"] == "error" and r["error"].startswith("prediction_failed")


def test_train_with_bad_dataset(tmp_path):
    csv = tmp_path / "bad.csv"
    csv.write_text("a;b\n1;2\n")
    with pytest.raises(ValueError):
        ml_tool.train_model(csv, tmp_path / "m.joblib")
