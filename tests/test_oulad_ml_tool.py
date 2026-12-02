"""OULAD ML tool: training (synthetic data), prediction contract, errors."""
import json

import joblib
import pytest

from src.tools import oulad_data as od
from src.tools import oulad_ml_tool as tool
from tests.oulad_fixtures import write_synthetic_oulad

EARLY = {"code_module": "AAA", "code_presentation": "2013J"}
MID = {**EARLY, "n_submitted": 2, "score_mean": 70}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("oulad")
    data = write_synthetic_oulad(root / "data")
    models = root / "models"
    metrics = tool.train_models(data_dir=data, model_dir=models)
    return models, metrics, data


def test_training_saves_artifacts_and_documents_target(trained):
    models, metrics, _ = trained
    for sc in ("early", "midterm"):
        assert (models / f"oulad_{sc}.joblib").exists()
    saved = json.loads((models / "oulad_metrics.json").read_text())
    assert saved["target"]["name"] == "Future Assessment Performance"
    assert "Not a final course grade" in saved["target"]["definition"]
    assert "withdrawal" in saved["target"]["scope"]


def test_same_student_split_for_both_scenarios(trained):
    _, metrics, _ = trained
    sp = metrics["split"]
    assert sp["n_students_train"] + sp["n_students_test"] == sp["n_students_total"]
    for sc, info in metrics["scenarios"].items():
        assert info["n_students_train"] <= sp["n_students_train"]
        assert info["n_students_test"] <= sp["n_students_test"]
    assert metrics["scenarios"]["early"]["prediction_day"] == 0
    assert metrics["scenarios"]["midterm"]["prediction_day"] == 100


def test_no_student_in_both_train_and_test_for_each_scenario(trained):
    _, metrics, data = trained
    tables = od.load_tables(data)
    clicks = od.aggregate_clicks(tables["vle"], data / "studentVle.csv")
    tr, te = od.student_split(tables["studentInfo"].id_student, metrics["split"]["test_size"], metrics["split"]["seed"])
    for sc, day in od.SCENARIO_DAYS.items():
        d = od.build_dataset(day, tables, clicks)
        assert len(d[d.id_student.isin(tr)]) == metrics["scenarios"][sc]["n_rows_train"]
        assert len(d[d.id_student.isin(te)]) == metrics["scenarios"][sc]["n_rows_test"]


def test_midterm_beats_baseline_and_features_are_scenario_specific(trained):
    _, metrics, _ = trained
    mid = metrics["scenarios"]["midterm"]
    assert mid["results"]["random_forest"]["rmse"] < mid["results"]["mean_baseline"]["rmse"]
    early_feats = metrics["scenarios"]["early"]["features"]
    flat = sum(early_feats.values(), [])
    assert not set(flat) & set(od.MIDTERM_ONLY)
    assert not set(sum(mid["features"].values(), [])) & od.FORBIDDEN_FEATURES


# ------------------------------------------------------------------ prediction contract
def test_early_prediction_envelope(trained):
    r = tool.predict_future_assessment(EARLY, model_dir=trained[0])
    assert r["status"] == "ok" and r["error"] is None
    d = r["data"]
    assert d["scenario"] == "early" and d["prediction_day"] == 0
    assert 0 <= d["predicted_future_assessment_performance"] <= 100
    assert d["target"] == "Future Assessment Performance"
    assert "PREDICTION" in d["label"] and "withdrawal" in d["scope_caveat"]
    assert d["model_test_metrics"] and d["baseline_test_metrics"]


def test_auto_selects_midterm_when_both_fields_given(trained):
    r = tool.predict_future_assessment(MID, model_dir=trained[0])
    assert r["status"] == "ok" and r["data"]["scenario"] == "midterm" and r["data"]["prediction_day"] == 100


@pytest.mark.parametrize("partial", [{"n_submitted": 2}, {"score_mean": 70}])
def test_only_one_of_pair_returns_missing_fields(trained, partial):
    r = tool.predict_future_assessment({**EARLY, **partial}, model_dir=trained[0])
    assert r["status"] == "error" and r["error"].startswith("missing_fields")


def test_explicit_early_ignores_midterm_fields_and_says_so(trained):
    r = tool.predict_future_assessment(MID, scenario="early", model_dir=trained[0])
    assert r["status"] == "ok" and r["data"]["scenario"] == "early"
    assert set(r["data"]["ignored_fields"]) == {"n_submitted", "score_mean"}


def test_explicit_midterm_requires_the_pair(trained):
    r = tool.predict_future_assessment(EARLY, scenario="midterm", model_dir=trained[0])
    assert r["status"] == "error" and r["error"].startswith("missing_fields")


def test_higher_past_scores_predict_higher_future_performance(trained):
    lo = tool.predict_future_assessment({**EARLY, "n_submitted": 3, "score_mean": 40}, model_dir=trained[0])
    hi = tool.predict_future_assessment({**EARLY, "n_submitted": 3, "score_mean": 90}, model_dir=trained[0])
    assert hi["data"]["predicted_future_assessment_performance"] > lo["data"]["predicted_future_assessment_performance"]


def test_optional_inputs_and_derived_submit_rate(trained):
    r = tool.predict_future_assessment(
        {**MID, "n_due": 4, "imd_band": "20-30%", "age_band": "0-35", "gender": "F",
         "highest_education": "A Level or Equivalent", "clicks_total": 120}, model_dir=trained[0])
    assert r["status"] == "ok" and r["data"]["inputs_used"]["submit_rate"] == 0.5


@pytest.mark.parametrize("bad,prefix", [
    ({"score_mean": 150}, "invalid_values"), ({"score_mean": "abc"}, "invalid_values"),
    ({"n_submitted": True}, "invalid_values"), ({"code_module": "ZZZ"}, "invalid_values"),
    ({"code_presentation": "soon"}, "invalid_values"), ({"gender": "X"}, "invalid_values"),
    ({"iq": 120}, "unknown_fields"),
])
def test_invalid_inputs(trained, bad, prefix):
    r = tool.predict_future_assessment({**MID, **bad}, model_dir=trained[0])
    assert r["status"] == "error" and r["error"].startswith(prefix)


def test_missing_required_and_non_dict(trained):
    assert tool.predict_future_assessment({}, model_dir=trained[0])["error"].startswith("missing_fields")
    assert tool.predict_future_assessment("x", model_dir=trained[0])["error"].startswith("invalid_input")
    assert tool.predict_future_assessment(EARLY, scenario="late", model_dir=trained[0])["error"].startswith("invalid_input")


def test_unseen_presentation_warns_but_predicts(trained):
    r = tool.predict_future_assessment({**EARLY, "code_presentation": "2020J"}, model_dir=trained[0])
    assert r["status"] == "ok" and r["data"]["warnings"]


def test_model_not_trained(tmp_path):
    r = tool.predict_future_assessment(EARLY, model_dir=tmp_path)
    assert r["status"] == "error" and r["error"].startswith("model_not_trained")


def test_corrupt_model(tmp_path):
    (tmp_path / "oulad_early.joblib").write_text("junk")
    r = tool.predict_future_assessment(EARLY, model_dir=tmp_path)
    assert r["status"] == "error" and r["error"].startswith("prediction_failed")


def test_bundle_records_prediction_day_and_features(trained):
    b = joblib.load(trained[0] / "oulad_early.joblib")
    assert b["day"] == 0 and b["features"] == od.all_feature_columns("early")
