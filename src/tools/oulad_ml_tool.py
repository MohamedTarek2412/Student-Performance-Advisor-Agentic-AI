"""ML regression tool: predict *Future Assessment Performance* from OULAD.

Target: weighted mean (0-100) of an enrolment's FUTURE TMA/CMA scores, i.e. non-exam,
non-banked assessments due after the prediction day T. It is NOT a final course grade and
it does NOT predict withdrawal or dropout: the model is trained and valid only for
"eligible" enrolments (registered and still enrolled at T, who go on to submit at least one
later scored TMA/CMA). See src/tools/oulad_data.py for the full definition and leakage rules.

Scenarios (prediction day T = module start day 0 / day 100):
  early    T=0   information available before the module starts
  midterm  T=100 adds clicks up to day 100 and scores of assessments due and submitted by day 100

Independent of LangChain/LangGraph. Public API:
    train_models(...)                      -> metrics dict
    predict_future_assessment(features, scenario=None, model_dir=None) -> ToolResult
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import functools

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config, timing
from src.logging_utils import get_logger
from src.schemas import ToolResult, error, ok
from src.tools import oulad_data as od

logger = get_logger(__name__)

TARGET_NAME = "Future Assessment Performance"
TARGET_DEFINITION = (
    "Weighted mean (0-100) of the student's eligible FUTURE TMA/CMA scores: non-exam, "
    "non-banked assessments due after the prediction day. Not a final course grade.")
SCOPE_CAVEAT = (
    "Valid only for students who remain enrolled and keep submitting TMA/CMA assessments. "
    "It does not predict withdrawal or dropout.")
LABEL = "PREDICTION - a statistical estimate, not an actual result"
# Chosen on a validation split carved from the TRAINING students only (the test set was never
# used): the smallest of 27 grid configs whose validation RMSE was within 1% of the previous
# 200-tree/unlimited-depth/leaf-3 forest. It was in fact slightly better and ~50x smaller.
RF_PARAMS = dict(n_estimators=50, max_depth=10, min_samples_leaf=25, n_jobs=-1)


def model_path(scenario: str, model_dir: Path | str | None = None) -> Path:
    return Path(model_dir or config.MODEL_DIR) / f"oulad_{scenario}.joblib"


# ----------------------------------------------------------------------------- training
def build_pipeline(estimator: Any, feats: dict[str, list[str]]) -> Pipeline:
    """All preprocessing lives inside the pipeline, so fitting on the train rows only fits
    every imputer, scaler and encoder on train data."""
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
         feats["numeric"]),
        ("log", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]),
         feats["log"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]),
         feats["categorical"]),
    ])
    return Pipeline([("pre", pre), ("model", estimator)])


def _metrics(y_true, y_pred) -> dict[str, float]:
    return {"mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
            "r2": round(float(r2_score(y_true, y_pred)), 3)}


def train_models(
    data_dir: Path | str | None = None,
    model_dir: Path | str | None = None,
    seed: int = 42,
    test_size: float = 0.2,
    use_click_cache: bool = True,
    tables: dict[str, pd.DataFrame] | None = None,
    clicks: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train and save both scenarios on one shared student-level split."""
    model_dir = Path(model_dir or config.MODEL_DIR)
    tables = tables if tables is not None else od.load_tables(data_dir)
    clicks = clicks if clicks is not None else od.load_clicks(
        tables, data_dir, cache=None if data_dir is None else Path(model_dir) / "_clicks_cache.pkl",
        use_cache=use_click_cache)

    all_students = tables["studentInfo"].id_student.unique()
    train_ids, test_ids = od.student_split(all_students, test_size, seed)
    assert not (train_ids & test_ids)

    metrics: dict[str, Any] = {
        "target": {"name": TARGET_NAME, "definition": TARGET_DEFINITION, "scope": SCOPE_CAVEAT},
        "split": {"strategy": "group split by id_student, shared by all scenarios", "seed": seed,
                  "test_size": test_size, "n_students_total": len(all_students),
                  "n_students_train": len(train_ids), "n_students_test": len(test_ids)},
        "scenarios": {},
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    si = tables["studentInfo"]
    categories = {c: sorted(si[c].dropna().unique().tolist())
                  for c in ("gender", "region", "disability", "highest_education",
                            "age_band", "imd_band", "code_module")}
    categories["code_presentation"] = sorted(tables["courses"].code_presentation.unique().tolist())
    course_lengths = {f"{r.code_module}|{r.code_presentation}": int(r.module_presentation_length)
                      for r in tables["courses"].itertuples()}

    for scenario, day in od.SCENARIO_DAYS.items():
        ds = od.build_dataset(day, tables, clicks)
        feats = od.scenario_features(scenario)
        cols = od.all_feature_columns(scenario)
        assert not set(cols) & od.FORBIDDEN_FEATURES
        tr = ds[ds.id_student.isin(train_ids)]
        te = ds[ds.id_student.isin(test_ids)]
        assert not (set(tr.id_student) & set(te.id_student))
        X_tr, y_tr, X_te, y_te = tr[cols], tr[od.TARGET], te[cols], te[od.TARGET]

        candidates = {"mean_baseline": DummyRegressor(strategy="mean"),
                      "linear_regression": LinearRegression(),
                      "random_forest": RandomForestRegressor(random_state=seed, **RF_PARAMS)}
        results, fitted = {}, {}
        for name, est in candidates.items():
            pipe = build_pipeline(est, feats).fit(X_tr, y_tr)
            fitted[name] = pipe
            results[name] = _metrics(y_te, np.clip(pipe.predict(X_te), 0, 100))
            logger.info("%s/%s: %s", scenario, name, results[name])

        info = {"prediction_day": day, "n_rows_train": len(tr), "n_rows_test": len(te),
                "n_rows_total_eligible": len(ds), "n_students_train": int(tr.id_student.nunique()),
                "n_students_test": int(te.id_student.nunique()),
                "target_mean_train": round(float(y_tr.mean()), 2),
                "target_std_train": round(float(y_tr.std()), 2),
                "features": feats, "selected_model": "random_forest", "results": results}
        metrics["scenarios"][scenario] = info
        joblib.dump({"pipeline": fitted["random_forest"], "scenario": scenario, "day": day,
                     "features": cols, "feature_groups": feats, "categories": categories,
                     "course_lengths": course_lengths, "info": info},
                    model_path(scenario, model_dir))

    (model_dir / "oulad_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


# ----------------------------------------------------------------------------- prediction
RAW_BASE = ["code_module", "code_presentation", "gender", "region", "disability",
            "highest_education", "age_band", "imd_band", "num_of_prev_attempts",
            "studied_credits", "date_registration"]
EARLY_EXTRA = ["clicks_prestart", "active_days_prestart"]
MIDTERM_EXTRA = od.MIDTERM_ONLY
REQUIRED = {"early": ["code_module", "code_presentation"],
            "midterm": ["code_module", "code_presentation", "n_submitted", "score_mean"]}
# The pair that triggers midterm auto-selection.
MIDTERM_PAIR = ["n_submitted", "score_mean"]
NUM_RANGES: dict[str, tuple[float, float]] = {
    "num_of_prev_attempts": (0, 10), "studied_credits": (0, 700), "date_registration": (-400, 400),
    "clicks_prestart": (0, 5e6), "active_days_prestart": (0, 40), "clicks_total": (0, 5e6),
    "active_days": (0, 130), "clicks_last28": (0, 5e6),
    "n_due": (0, 60), "n_submitted": (0, 60), "submit_rate": (0, 1),
    "score_mean": (0, 100), "score_wmean": (0, 100), "score_last": (0, 100), "score_min": (0, 100),
    "mean_days_early": (-300, 300),
    **{c: (0, 5e6) for c in od.CLICK_GROUP_COLS},
}


@functools.lru_cache(maxsize=4)
def _load_bundle(path: str, mtime_ns: int, size: int) -> dict:
    """Load a saved model once per file version (a retrained file has a new mtime/size, so it is never stale)."""
    return joblib.load(path)


def load_model(path: Path) -> dict:
    st = path.stat()
    return _load_bundle(str(path), st.st_mtime_ns, st.st_size)


# Imputation: fields the student does not give are NOT defaulted by this tool; the saved pipeline fills them with
# the median (numbers) or the most frequent value (categories) of the training students. Reported with every prediction.
IMPUTATION_NOTE = ("Fields that were not provided were filled by the model's preprocessing with typical values from the "
                   "training students (median for numbers, most frequent for categories); the estimate is therefore less "
                   "personal. Required fields are never defaulted.")


def _provided(features: dict, name: str) -> bool:
    return features.get(name) is not None


def _select_scenario(features: dict, scenario: str | None) -> tuple[str | None, str | None]:
    """Return (scenario, error). Auto rule: both midterm-pair fields -> midterm; neither ->
    early; exactly one -> missing_fields."""
    if scenario is not None:
        if scenario not in od.SCENARIO_DAYS:
            return None, f"invalid_input: scenario must be one of {list(od.SCENARIO_DAYS)}"
        return scenario, None
    given = [f for f in MIDTERM_PAIR if _provided(features, f)]
    if len(given) == 2:
        return "midterm", None
    if len(given) == 1:
        missing = [f for f in MIDTERM_PAIR if f not in given]
        return None, f"missing_fields: {missing} (midterm needs both {MIDTERM_PAIR}; omit both for an early prediction)"
    return "early", None


def _validate(features: Any, scenario: str, bundle: dict) -> tuple[dict | None, list, list, str | None]:
    """Return (clean, ignored_fields, warnings, error)."""
    allowed = set(RAW_BASE + EARLY_EXTRA + MIDTERM_EXTRA)
    unknown = sorted(set(features) - allowed)
    if unknown:
        return None, [], [], f"unknown_fields: {unknown}. Allowed: {sorted(allowed)}"
    scenario_fields = set(RAW_BASE + EARLY_EXTRA + (MIDTERM_EXTRA if scenario == "midterm" else []))
    ignored = sorted(f for f in features if features[f] is not None and f not in scenario_fields)
    missing = [f for f in REQUIRED[scenario] if not _provided(features, f)]
    if missing:
        return None, ignored, [], f"missing_fields: {missing}"

    cats = bundle["categories"]
    clean: dict[str, Any] = {}
    warns: list[str] = []
    problems: list[str] = []
    for name, value in features.items():
        if value is None or name in ignored:
            continue
        if name == "code_presentation":
            v = str(value).strip().upper()
            if not re.fullmatch(r"\d{4}[BJ]", v):
                problems.append("code_presentation must look like '2014J' or '2014B'")
            else:
                clean[name] = v
                if v not in cats["code_presentation"]:
                    warns.append(f"presentation {v} was not in the training data {cats['code_presentation']}")
        elif name in cats:
            if str(value) not in cats[name]:
                problems.append(f"{name}={value!r} not in {cats[name]}")
            else:
                clean[name] = str(value)
        else:
            lo, hi = NUM_RANGES[name]
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                problems.append(f"{name} must be a number")
                continue
            try:
                num = float(value)
            except ValueError:
                problems.append(f"{name} must be a number")
                continue
            if not np.isfinite(num) or not lo <= num <= hi:
                problems.append(f"{name}={value} out of range [{lo}, {hi}]")
            else:
                clean[name] = num
    if problems:
        return None, ignored, warns, "invalid_values: " + "; ".join(problems)
    if scenario == "midterm" and "n_due" in clean and "submit_rate" not in clean and clean["n_due"] > 0:
        clean["submit_rate"] = min(1.0, clean["n_submitted"] / clean["n_due"])
    return clean, ignored, warns, None


def _feature_row(clean: dict, bundle: dict) -> pd.DataFrame:
    pres = clean["code_presentation"]
    row: dict[str, Any] = {c: np.nan for c in bundle["features"]}
    row.update(clean)
    row["presentation_year"] = int(pres[:4])
    row["term"] = pres[4]
    row["module_presentation_length"] = bundle["course_lengths"].get(
        f"{clean['code_module']}|{pres}", np.nan)
    row["imd_ord"] = od.imd_to_ord(clean.get("imd_band"))
    row["age_ord"] = od.age_to_ord(clean.get("age_band"))
    row["edu_ord"] = od.edu_to_ord(clean.get("highest_education"))
    return pd.DataFrame([{c: row.get(c, np.nan) for c in bundle["features"]}],
                        columns=bundle["features"]).astype(
        {c: "object" for c in bundle["feature_groups"]["categorical"]})


def predict_future_assessment(
    features: dict[str, Any],
    scenario: str | None = None,
    model_dir: Path | str | None = None,
) -> ToolResult:
    """Predict Future Assessment Performance (0-100). Never raises; uses the common envelope."""
    if not isinstance(features, dict):
        return error("invalid_input: features must be a dict")
    chosen, err = _select_scenario(features, scenario)
    if err:
        return error(err)
    path = model_path(chosen, model_dir)
    if not path.exists():
        return error(f"model_not_trained: {path} not found; run scripts/train_oulad_model.py")
    try:
        with timing.span("ml.model_load"):
            bundle = load_model(path)
    except Exception as exc:  # corrupt file, version mismatch, ...
        logger.exception("model load failed")
        return error(f"prediction_failed: {type(exc).__name__}: {exc}")

    clean, ignored, warns, err = _validate(features, chosen, bundle)
    if err:
        return error(err)
    try:
        row = _feature_row(clean, bundle)
        with timing.span("ml.predict", scenario=chosen):
            pred = float(np.clip(bundle["pipeline"].predict(row)[0], 0, 100))
    except Exception as exc:
        logger.exception("prediction failed")
        return error(f"prediction_failed: {type(exc).__name__}: {exc}")

    info = bundle["info"]
    res = info["results"]
    note = ("Moderate-confidence estimate using in-course information."
            if chosen == "midterm" else
            "Low-confidence estimate: only pre-start information was used; individual predictions are rough.")
    return ok({
        "predicted_future_assessment_performance": round(pred, 2),
        "target": TARGET_NAME,
        "scale": "0-100 (weighted mean of future TMA/CMA scores)",
        "scenario": chosen,
        "prediction_day": bundle["day"],
        "label": LABEL,
        "scope_caveat": SCOPE_CAVEAT,
        "confidence_note": note,
        "warnings": warns,
        "inputs_used": clean,
        "ignored_fields": ignored,
        "required_fields": REQUIRED[chosen],
        "optional_fields_provided": sorted(f for f in clean if f not in REQUIRED[chosen]),
        "imputed_fields": sorted(
            f for f in (RAW_BASE + EARLY_EXTRA + (MIDTERM_EXTRA if chosen == "midterm" else []))
            if f not in clean),
        "imputation_note": IMPUTATION_NOTE,
        "optional_fields_not_provided": sorted(      # same list as imputed_fields (kept for older callers)
            f for f in (RAW_BASE + EARLY_EXTRA + (MIDTERM_EXTRA if chosen == "midterm" else []))
            if f not in clean),
        "model_test_metrics": res["random_forest"],
        "baseline_test_metrics": res["mean_baseline"],
    })
