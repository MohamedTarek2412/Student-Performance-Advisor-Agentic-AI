"""OULAD data preparation for the "Future Assessment Performance" regression task.

Unit of observation: one student's enrolment in one module-presentation.

TARGET (Future Assessment Performance, 0-100): the weighted mean score of the
enrolment's *future* TMA/CMA assessments, i.e. non-exam, non-banked, scored assessments
whose due date is AFTER the prediction day T. Weights are the assessment weights
(unweighted mean when all weights are 0, e.g. module GGG). It is NOT a final course grade.
Submission-date handling: an assessment belongs to the target iff its DUE date is after T.
Whether the student submitted it late, or early (even before T), does not change that; only
a recorded, non-banked score is required. Assessments with weight 0 carry no weight in a
mixed group (as in the course's own grading). If several submissions existed for one
assessment, the latest would count (the published data has none).

POPULATION (survivorship): only enrolments registered by T, not unregistered by T, with at
least one future scored TMA/CMA. Predictions are therefore conditional on the student
continuing to submit work; withdrawal/dropout is not modelled.

LEAKAGE RULES (enforced by construction, verified in tests):
  * click features use only clicks with date <= T;
  * score features use only assessments DUE on/before T that were SUBMITTED on/before T;
  * the target uses only assessments due after T, so feature and target assessment sets are
    disjoint (an early submission of a future assessment is never a feature);
  * `final_result`, `date_unregistration` and ids are never features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config

KEY = ["code_module", "code_presentation", "id_student"]
SCENARIO_DAYS = {"early": 0, "midterm": 100}
MAX_DAY = max(SCENARIO_DAYS.values())
TARGET = "future_assessment_performance"
N_FUTURE = "n_future_assessments"
GROUPS = ["forumng", "oucontent", "resource", "subpage", "url", "quiz", "homepage", "other"]

EDU_ORDER = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
             "HE Qualification": 3, "Post Graduate Qualification": 4}
AGE_ORDER = {"0-35": 0, "35-55": 1, "55<=": 2}

NUMERIC_BASE = ["num_of_prev_attempts", "studied_credits", "date_registration",
                "module_presentation_length", "imd_ord", "age_ord", "edu_ord", "presentation_year"]
CATEGORICAL = ["code_module", "term", "gender", "region", "disability"]
CLICK_GROUP_COLS = [f"clicks_{g}" for g in GROUPS]
SCORE_COLS = ["n_due", "n_submitted", "submit_rate", "score_mean", "score_wmean",
              "score_last", "score_min", "mean_days_early"]
# Features that exist only at the midterm prediction point (not available at T=0).
MIDTERM_ONLY = (["clicks_total", "active_days", "clicks_last28"] + CLICK_GROUP_COLS + SCORE_COLS)
# Never features, whatever happens (documented leakage sources + identifiers).
FORBIDDEN_FEATURES = {"final_result", "date_unregistration", "id_student", "id_assessment",
                      TARGET, N_FUTURE}


def scenario_features(scenario: str) -> dict[str, list[str]]:
    """Feature lists per scenario: plain numeric, log1p numeric, categorical."""
    if scenario == "early":
        return {"numeric": NUMERIC_BASE + ["active_days_prestart"],
                "log": ["clicks_prestart"], "categorical": list(CATEGORICAL)}
    if scenario == "midterm":
        plain = NUMERIC_BASE + ["active_days_prestart", "active_days"] + SCORE_COLS
        return {"numeric": plain,
                "log": ["clicks_prestart", "clicks_total", "clicks_last28"] + CLICK_GROUP_COLS,
                "categorical": list(CATEGORICAL)}
    raise ValueError(f"unknown scenario: {scenario!r}")


def all_feature_columns(scenario: str) -> list[str]:
    f = scenario_features(scenario)
    return f["numeric"] + f["log"] + f["categorical"]


# ----------------------------------------------------------------------------- ordinals
def imd_to_ord(v) -> float:
    """'0-10%' -> 0 ... '90-100%' -> 9 (tolerates the dataset's '10-20' without '%')."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return float("nan")
    return float(str(v).replace("%", "").split("-")[0]) / 10.0


def edu_to_ord(v) -> float:
    return float(EDU_ORDER.get(v, np.nan)) if not pd.isna(v) else float("nan")


def age_to_ord(v) -> float:
    return float(AGE_ORDER.get(v, np.nan)) if not pd.isna(v) else float("nan")


# ----------------------------------------------------------------------------- loading
def load_tables(data_dir: Path | str | None = None) -> dict[str, pd.DataFrame]:
    """Load the six small tables (the 10.6M-row click log is handled by aggregate_clicks)."""
    d = Path(data_dir or config.OULAD_DIR)
    names = ("courses", "assessments", "vle", "studentInfo", "studentRegistration", "studentAssessment")
    return {n: pd.read_csv(d / f"{n}.csv", na_values=["?", ""]) for n in names}


def aggregate_clicks(
    vle: pd.DataFrame,
    clicks_csv: Path | str,
    max_day: int = MAX_DAY,
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    """Chunked pass over studentVle.csv.

    Keeps only days <= max_day (later clicks are never needed for any scenario) and sums
    `sum_click` per (enrolment, day, activity group). Duplicate rows are SUMMED, never
    dropped: they are repeat sessions on the same day. Memory stays bounded by one chunk
    plus the (much smaller) aggregate.
    """
    groups = pd.CategoricalDtype(GROUPS)
    mods = pd.CategoricalDtype(sorted(vle.code_module.unique()))
    pres = pd.CategoricalDtype(sorted(vle.code_presentation.unique()))
    site_group = vle.set_index("id_site").activity_type.map(lambda a: a if a in GROUPS[:-1] else "other")
    parts = []
    reader = pd.read_csv(
        clicks_csv, chunksize=chunksize, usecols=KEY + ["id_site", "date", "sum_click"],
        dtype={"id_student": "int64", "id_site": "int64", "date": "int32", "sum_click": "int32"})
    for chunk in reader:
        chunk = chunk[chunk["date"] <= max_day]
        if chunk.empty:
            continue
        chunk = chunk.assign(
            code_module=chunk.code_module.astype(mods),
            code_presentation=chunk.code_presentation.astype(pres),
            group=chunk.id_site.map(site_group).fillna("other").astype(groups))
        parts.append(chunk.groupby(KEY + ["date", "group"], observed=True, as_index=False)
                     .sum_click.sum())
    if not parts:
        return pd.DataFrame(columns=KEY + ["date", "group", "clicks"])
    out = pd.concat(parts, ignore_index=True)
    out = out.groupby(KEY + ["date", "group"], observed=True, as_index=False).sum_click.sum()
    return out.rename(columns={"sum_click": "clicks"})


def load_clicks(
    tables: dict[str, pd.DataFrame],
    data_dir: Path | str | None = None,
    cache: Path | str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Aggregated clicks, cached locally (pickle written by this module) after one scan."""
    d = Path(data_dir or config.OULAD_DIR)
    cache = Path(cache or config.PROCESSED_DIR / "clicks_daily.pkl")
    if use_cache and cache.exists():
        return pd.read_pickle(cache)
    clicks = aggregate_clicks(tables["vle"], d / "studentVle.csv")
    cache.parent.mkdir(parents=True, exist_ok=True)
    clicks.to_pickle(cache)
    return clicks


# ----------------------------------------------------------------------------- features
def _scored_submissions(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Scored, non-exam, non-banked submissions with their assessment's due date/weight."""
    a = tables["assessments"].rename(columns={"date": "due"})
    x = tables["studentAssessment"].merge(a, on="id_assessment", how="inner")
    x = x[(x.assessment_type != "Exam") & (x.is_banked == 0) & x.score.notna() & x.due.notna()]
    # The published data has one submission per (assessment, student); if that ever failed
    # to hold, keep only the latest submission so nothing is double counted.
    return x.sort_values("date_submitted").drop_duplicates(["id_assessment", "id_student"], keep="last")


def build_target(subs: pd.DataFrame, day: int) -> pd.DataFrame:
    """Future Assessment Performance: weighted mean of scores of assessments due after `day`."""
    f = subs[subs.due > day].assign(ws=lambda d: d.weight * d.score)
    g = f.groupby(KEY).agg(ws=("ws", "sum"), w=("weight", "sum"),
                           s=("score", "mean"), n=("score", "size"))
    g[TARGET] = (g.ws / g.w.where(g.w > 0)).where(g.w > 0, g.s)
    g[N_FUTURE] = g.n
    return g[[TARGET, N_FUTURE]].reset_index()


def _score_features(subs: pd.DataFrame, assessments: pd.DataFrame, day: int) -> pd.DataFrame:
    """Past-assessment features: due <= day AND submitted <= day (target set excluded)."""
    p = subs[(subs.due <= day) & (subs.date_submitted <= day)].copy()
    p["ws"] = p.weight * p.score
    p["early"] = p.due - p.date_submitted
    g = p.groupby(KEY)
    out = g.agg(n_submitted=("score", "size"), score_mean=("score", "mean"),
                score_min=("score", "min"), ws=("ws", "sum"), w=("weight", "sum"),
                mean_days_early=("early", "mean"))
    out["score_wmean"] = (out.ws / out.w.where(out.w > 0)).where(out.w > 0, out.score_mean)
    last = p.sort_values(["date_submitted", "id_assessment"]).groupby(KEY).score.last()
    out["score_last"] = last
    return out[["n_submitted", "score_mean", "score_wmean", "score_last", "score_min",
                "mean_days_early"]].reset_index()


def _click_features(clicks: pd.DataFrame, day: int) -> pd.DataFrame:
    c = clicks[clicks["date"] <= day]
    if c.empty:
        return pd.DataFrame(columns=KEY)
    g = c.groupby(KEY, observed=True)
    out = pd.DataFrame({"clicks_total": g.clicks.sum(), "active_days": g.date.nunique()})
    pre = c[c["date"] < 0].groupby(KEY, observed=True)
    out["clicks_prestart"] = pre.clicks.sum()
    out["active_days_prestart"] = pre.date.nunique()
    out["clicks_last28"] = c[c["date"] > day - 28].groupby(KEY, observed=True).clicks.sum()
    by_group = c.groupby(KEY + ["group"], observed=True).clicks.sum().unstack("group")
    for grp in GROUPS:
        out[f"clicks_{grp}"] = by_group[grp] if grp in by_group.columns else 0
    out = out.reset_index()
    for col in ("code_module", "code_presentation"):
        out[col] = out[col].astype(str)
    return out


def build_dataset(day: int, tables: dict[str, pd.DataFrame], clicks: pd.DataFrame) -> pd.DataFrame:
    """One row per ELIGIBLE enrolment at prediction day `day`, with features and target."""
    pk = ["code_module", "code_presentation"]
    enrol = (tables["studentInfo"].merge(tables["studentRegistration"], on=KEY, how="inner")
             .merge(tables["courses"], on=pk, how="left"))
    registered = enrol.date_registration.isna() | (enrol.date_registration <= day)
    still_enrolled = enrol.date_unregistration.isna() | (enrol.date_unregistration > day)
    enrol = enrol[registered & still_enrolled]

    subs = _scored_submissions(tables)
    enrol = enrol.merge(build_target(subs, day), on=KEY, how="inner")  # eligibility filter

    enrol = enrol.merge(_click_features(clicks, day), on=KEY, how="left")
    click_cols = ["clicks_total", "active_days", "clicks_prestart", "active_days_prestart",
                  "clicks_last28"] + CLICK_GROUP_COLS
    for col in click_cols:
        enrol[col] = enrol[col].fillna(0.0) if col in enrol else 0.0

    enrol = enrol.merge(_score_features(subs, tables["assessments"], day), on=KEY, how="left")
    a = tables["assessments"]
    n_due = (a[(a.assessment_type != "Exam") & (a.date <= day)]
             .groupby(pk).size().rename("n_due").reset_index())
    enrol = enrol.merge(n_due, on=pk, how="left")
    enrol["n_due"] = enrol.n_due.fillna(0)
    enrol["n_submitted"] = enrol.n_submitted.fillna(0)
    enrol["submit_rate"] = (enrol.n_submitted / enrol.n_due.where(enrol.n_due > 0))

    enrol["imd_ord"] = enrol.imd_band.map(imd_to_ord)
    enrol["age_ord"] = enrol.age_band.map(age_to_ord)
    enrol["edu_ord"] = enrol.highest_education.map(edu_to_ord)
    enrol["presentation_year"] = enrol.code_presentation.str[:4].astype(int)
    enrol["term"] = enrol.code_presentation.str[4]
    return enrol.reset_index(drop=True)


# ----------------------------------------------------------------------------- splitting
def student_split(student_ids, test_size: float = 0.2, seed: int = 42) -> tuple[set, set]:
    """Deterministic split BY STUDENT. Use the same full id list for every scenario so a
    student lands on the same side in all of them, and never on both sides."""
    ids = np.array(sorted(set(student_ids)))
    perm = np.random.RandomState(seed).permutation(len(ids))
    n_test = int(round(len(ids) * test_size))
    test = set(ids[perm[:n_test]].tolist())
    train = set(ids[perm[n_test:]].tolist())
    return train, test
