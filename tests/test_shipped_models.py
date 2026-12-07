"""REAL-ARTIFACT tests: the trained models that ship in models/ (no synthetic data, no retraining).

Inputs are built from the metadata saved inside each .joblib (categories, course lengths, feature lists), never guessed.
If an artifact is missing or corrupted these tests fail with an instruction to run scripts/train_oulad_model.py.
"""
import json

import joblib
import pytest

from src import config
from src.tools import oulad_ml_tool as ml

MODEL_DIR = config.MODEL_DIR
SCENARIOS = ("early", "midterm")


def load_bundle(scenario: str) -> dict:
    path = ml.model_path(scenario, MODEL_DIR)
    assert path.exists(), f"{path} is missing: run scripts/train_oulad_model.py"
    try:
        return joblib.load(path)
    except Exception as exc:                                     # corrupted file
        pytest.fail(f"{path} cannot be loaded ({type(exc).__name__}: {exc}); retrain with scripts/train_oulad_model.py")


@pytest.fixture(autouse=True)
def never_retrain(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("these tests must use the shipped models, not retrain")
    monkeypatch.setattr(ml, "train_models", boom)


@pytest.fixture(scope="module")
def bundles():
    return {s: load_bundle(s) for s in SCENARIOS}


@pytest.fixture(scope="module")
def course(bundles):
    """A real (module, presentation) pair taken from the saved course-length table, e.g. BBB / 2014J."""
    module, presentation = sorted(bundles["early"]["course_lengths"])[0].split("|")
    assert module in bundles["early"]["categories"]["code_module"]
    return {"code_module": module, "code_presentation": presentation}


def test_both_artifacts_and_the_metrics_file_exist_and_load(bundles):
    assert (MODEL_DIR / "oulad_metrics.json").exists()
    for scenario, b in bundles.items():
        assert b["scenario"] == scenario and b["day"] == {"early": 0, "midterm": 100}[scenario]
        assert {"pipeline", "features", "feature_groups", "categories", "course_lengths", "info"} <= set(b)
        assert hasattr(b["pipeline"], "predict")


def test_saved_feature_metadata_matches_the_metrics_file(bundles):
    metrics = json.loads((MODEL_DIR / "oulad_metrics.json").read_text(encoding="utf-8"))
    for scenario, b in bundles.items():
        saved = metrics["scenarios"][scenario]
        assert b["info"]["results"] == saved["results"]
        flat = [c for group in saved["features"].values() for c in group]
        assert sorted(flat) == sorted(b["features"])


def test_early_prediction_with_the_shipped_model(course):
    r = ml.predict_future_assessment(dict(course), model_dir=MODEL_DIR)
    assert r["status"] == "ok" and r["error"] is None
    d = r["data"]
    assert d["scenario"] == "early" and d["prediction_day"] == 0
    assert 0 <= d["predicted_future_assessment_performance"] <= 100
    assert d["target"] == "Future Assessment Performance" and d["label"].startswith("PREDICTION")
    assert "does not predict withdrawal" in d["scope_caveat"]
    assert {"mae", "rmse", "r2"} <= set(d["model_test_metrics"]) and "mae" in d["baseline_test_metrics"]


def test_midterm_prediction_with_the_shipped_model(course):
    features = {**course, "n_submitted": 4, "score_mean": 72.5}
    r = ml.predict_future_assessment(features, model_dir=MODEL_DIR)
    assert r["status"] == "ok"
    d = r["data"]
    assert d["scenario"] == "midterm" and d["prediction_day"] == 100
    assert 0 <= d["predicted_future_assessment_performance"] <= 100
    assert d["inputs_used"]["n_submitted"] == 4.0 and d["inputs_used"]["score_mean"] == 72.5


def test_predictions_are_deterministic_and_react_to_the_inputs(course):
    a = ml.predict_future_assessment({**course, "n_submitted": 5, "score_mean": 95}, model_dir=MODEL_DIR)
    b = ml.predict_future_assessment({**course, "n_submitted": 5, "score_mean": 95}, model_dir=MODEL_DIR)
    low = ml.predict_future_assessment({**course, "n_submitted": 5, "score_mean": 20}, model_dir=MODEL_DIR)
    key = "predicted_future_assessment_performance"
    assert a["data"][key] == b["data"][key]
    assert a["data"][key] > low["data"][key]                      # a higher average score gives a higher estimate


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_the_saved_pipeline_predicts_for_a_row_built_from_its_own_metadata(bundles, course, scenario):
    b = bundles[scenario]
    clean = dict(course)
    if scenario == "midterm":
        clean.update(n_submitted=3.0, score_mean=60.0)
    row = ml._feature_row(clean, b)
    assert list(row.columns) == b["features"]
    raw = float(b["pipeline"].predict(row)[0])
    assert raw == raw and abs(raw) < 1000                          # a finite number (the tool itself clips to 0-100)


@pytest.mark.parametrize("bad, code", [
    ({"code_presentation": "2014J"}, "missing_fields"),
    ({"code_module": "BBB"}, "missing_fields"),
    ({"code_module": "BBB", "code_presentation": "2014X"}, "invalid_values"),
    ({"code_module": "NOPE", "code_presentation": "2014J"}, "invalid_values"),
    ({"code_module": "BBB", "code_presentation": "2014J", "gender": "Q"}, "invalid_values"),
    ({"code_module": "BBB", "code_presentation": "2014J", "n_submitted": 3}, "missing_fields"),       # half a midterm pair
    ({"code_module": "BBB", "code_presentation": "2014J", "n_submitted": 3, "score_mean": 150}, "invalid_values"),
    ({"code_module": "BBB", "code_presentation": "2014J", "favourite_colour": "red"}, "unknown_fields"),
])
def test_invalid_input_is_a_structured_error_with_the_shipped_model(bad, code):
    r = ml.predict_future_assessment(bad, model_dir=MODEL_DIR)
    assert r["status"] == "error" and r["data"] is None and r["error"].startswith(code), r


def test_non_dict_input_and_unknown_scenario_are_errors():
    assert ml.predict_future_assessment("BBB", model_dir=MODEL_DIR)["error"].startswith("invalid_input")
    r = ml.predict_future_assessment({"code_module": "BBB", "code_presentation": "2014J"}, scenario="weekly", model_dir=MODEL_DIR)
    assert r["error"].startswith("invalid_input")


def test_a_missing_model_directory_is_reported_not_raised(tmp_path):
    r = ml.predict_future_assessment({"code_module": "BBB", "code_presentation": "2014J"}, model_dir=tmp_path)
    assert r["status"] == "error" and r["error"].startswith("model_not_trained") and "train_oulad_model.py" in r["error"]


# ============================================================ required vs optional vs defaulted (REAL shipped model)
REQUIRED_EARLY = {"code_module", "code_presentation"}


def test_only_the_two_required_fields_are_enough_and_the_rest_is_reported_as_filled_in(course):
    d = ml.predict_future_assessment(dict(course), model_dir=MODEL_DIR)["data"]
    assert d["required_fields"] == ["code_module", "code_presentation"]
    assert set(d["inputs_used"]) == REQUIRED_EARLY                        # nothing was added to what the student gave
    assert d["optional_fields_provided"] == []
    for field in ("gender", "region", "highest_education", "imd_band", "age_band", "disability", "num_of_prev_attempts",
                  "studied_credits", "date_registration", "clicks_prestart", "active_days_prestart"):
        assert field in d["imputed_fields"], field
    assert d["imputed_fields"] == d["optional_fields_not_provided"]       # same list under the older name
    assert "never defaulted" in d["imputation_note"] and "median" in d["imputation_note"]


def test_provided_optional_fields_are_used_exactly_and_are_not_reported_as_filled_in(course):
    given = {**course, "gender": "M", "age_band": "0-35", "region": "East Anglian Region", "highest_education": "A Level or Equivalent",
             "imd_band": "0-10%", "disability": "N", "num_of_prev_attempts": 0, "studied_credits": 60}
    d = ml.predict_future_assessment(given, model_dir=MODEL_DIR)["data"]
    assert d["inputs_used"] == {**{k: v for k, v in given.items() if not isinstance(v, int)}, "num_of_prev_attempts": 0.0, "studied_credits": 60.0}
    assert sorted(d["optional_fields_provided"]) == sorted(set(given) - REQUIRED_EARLY)
    assert not {"gender", "region", "studied_credits"} & set(d["imputed_fields"])
    alone = ml.predict_future_assessment(dict(course), model_dir=MODEL_DIR)["data"]["predicted_future_assessment_performance"]
    assert 0 <= alone <= 100 and 0 <= d["predicted_future_assessment_performance"] <= 100


def test_a_required_field_is_never_defaulted(course):
    r = ml.predict_future_assessment({"code_module": course["code_module"], "gender": "M"}, model_dir=MODEL_DIR)
    assert r["status"] == "error" and r["error"].startswith("missing_fields") and "code_presentation" in r["error"] and r["data"] is None


def test_invalid_values_are_named_not_replaced(course):
    r = ml.predict_future_assessment({**course, "gender": "Unknown", "studied_credits": -500, "imd_band": "Invalid"}, model_dir=MODEL_DIR)
    assert r["status"] == "error" and r["error"].startswith("invalid_values")
    for field in ("gender", "studied_credits", "imd_band"):
        assert field in r["error"]


def test_the_model_file_is_loaded_once_and_reloaded_when_it_changes(tmp_path):
    import shutil
    import time as _t
    src = ml.model_path("early", MODEL_DIR)
    copy = tmp_path / "oulad_early.joblib"
    shutil.copy(src, copy)
    a, b = ml.load_model(copy), ml.load_model(copy)
    assert a is b                                                         # cached: no second disk read
    _t.sleep(0.02)
    shutil.copy(ml.model_path("midterm", MODEL_DIR), copy)               # a different file with the same name
    assert ml.load_model(copy) is not a and ml.load_model(copy)["scenario"] == "midterm"      # never stale


# ============================================================ through the agent (SCRIPTED LLM, REAL shipped model)
def test_the_answer_lists_the_inputs_used_and_the_fields_that_were_filled_in(tmp_path):
    from src.agent import AdvisorAgent
    from src.agent.tools import ML_TOOL, build_tools
    from tests.agent_helpers import ScriptedLLM, call, say
    llm = ScriptedLLM([call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"})), say("About 73.")])
    agent = AdvisorAgent(llm=llm, tools=build_tools(), log_path=tmp_path / "log.jsonl")
    r = agent.ask("I am in module BBB, presentation 2014J. Predict my performance.")
    assert "Prediction inputs actually used: code_module=BBB, code_presentation=2014J" in r.response
    assert "Not provided, so filled by the model's preprocessing with typical training values:" in r.response
    assert "gender" in r.response and "Required fields are never defaulted" in r.response
    assert "not a final course grade" in r.response
