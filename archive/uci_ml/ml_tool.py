"""ML regression tool: predict a student's final grade (G3, 0-20).

Independent of LangChain/LangGraph. Public API:
    train_model(csv_path, model_path) -> dict   (metrics)
    predict_performance(features, model_path)   -> ToolResult
"""
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.logging_utils import get_logger
from src.schemas import ToolResult, error, ok

logger = get_logger(__name__)

TARGET = "G3"
SCALE = "0-20 final grade (G3)"

# name -> (min, max) for numeric features
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4),
    "studytime": (1, 4), "failures": (0, 4), "famrel": (1, 5), "freetime": (1, 5),
    "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, 93), "G1": (0, 20), "G2": (0, 20),
}
CATEGORICAL_VALUES: dict[str, set[str]] = {
    c: {"yes", "no"} for c in
    ("schoolsup", "famsup", "paid", "activities", "higher", "internet", "romantic")
}
# Must be supplied by the caller; everything else is optional and imputed.
REQUIRED = ["studytime", "failures", "absences", "G1", "G2"]

NUMERIC = list(NUMERIC_RANGES)
CATEGORICAL = list(CATEGORICAL_VALUES)
FEATURES = NUMERIC + CATEGORICAL


def _build_pipeline(model: Any) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def _metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
    }


def train_model(
    csv_path: Path | str | None = None,
    model_path: Path | str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train baseline, linear and random-forest models; save the random forest + metrics."""
    csv_path = Path(csv_path or config.DATA_DIR / "raw" / "student-mat.csv")
    model_path = Path(model_path or config.MODEL_PATH)

    df = pd.read_csv(csv_path, sep=";")
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df.dropna(subset=[TARGET])
    X, y = df[FEATURES], df[TARGET].astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=random_state)

    candidates = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=random_state),
    }
    results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}
    for name, est in candidates.items():
        pipe = _build_pipeline(est).fit(X_tr, y_tr)
        fitted[name] = pipe
        results[name] = _metrics(y_te, np.clip(pipe.predict(X_te), 0, 20))
        logger.info("%s: %s", name, results[name])

    final = fitted["random_forest"]
    metrics = {
        "target": TARGET, "n_train": len(X_tr), "n_test": len(X_te),
        "features": FEATURES, "selected_model": "random_forest", "results": results,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "features": FEATURES, "metrics": metrics}, model_path)
    (model_path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _validate(features: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Return (clean_features, error_message)."""
    if not isinstance(features, dict):
        return None, "invalid_input: features must be a dict"
    unknown = sorted(set(features) - set(FEATURES))
    if unknown:
        return None, f"unknown_fields: {unknown}. Allowed: {FEATURES}"
    missing = [f for f in REQUIRED if features.get(f) is None]
    if missing:
        return None, f"missing_fields: {missing}"

    clean: dict[str, Any] = {}
    problems: list[str] = []
    for name, value in features.items():
        if value is None:
            continue
        if name in NUMERIC_RANGES:
            lo, hi = NUMERIC_RANGES[name]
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
                continue
            clean[name] = num
        else:
            v = str(value).strip().lower()
            if v not in CATEGORICAL_VALUES[name]:
                problems.append(f"{name} must be 'yes' or 'no'")
                continue
            clean[name] = v
    if problems:
        return None, "invalid_values: " + "; ".join(problems)
    return clean, None


def predict_performance(
    features: dict[str, Any], model_path: Path | str | None = None
) -> ToolResult:
    """Predict the final grade (G3, 0-20). Never raises; errors use the common envelope."""
    clean, err = _validate(features)
    if err:
        return error(err)

    model_path = Path(model_path or config.MODEL_PATH)
    if not model_path.exists():
        return error(f"model_not_trained: {model_path} not found; run scripts/train_model.py")
    try:
        bundle = joblib.load(model_path)
        row = pd.DataFrame([{f: clean.get(f, np.nan) for f in bundle["features"]}])
        pred = float(np.clip(bundle["pipeline"].predict(row)[0], 0, 20))
    except Exception as exc:  # corrupt model file, sklearn version mismatch, ...
        logger.exception("prediction failed")
        return error(f"prediction_failed: {type(exc).__name__}: {exc}")

    res = bundle["metrics"]["results"][bundle["metrics"]["selected_model"]]
    return ok({
        "predicted_final_grade": round(pred, 2),
        "scale": SCALE,
        "label": "PREDICTION - an estimate from a statistical model, not an actual result",
        "inputs_used": clean,
        "optional_fields_not_provided": [f for f in FEATURES if f not in clean],
        "model_test_metrics": res,
    })
