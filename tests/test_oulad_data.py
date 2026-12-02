"""OULAD data layer: target construction, prediction-day filtering, splitting, leakage."""
import numpy as np
import pandas as pd
import pytest

from src.tools import oulad_data as od
from src.tools.oulad_ml_tool import build_pipeline
from tests.oulad_fixtures import handcrafted


@pytest.fixture()
def hc():
    return handcrafted()


def ds(day, hc):
    tables, clicks = hc
    return od.build_dataset(day, tables, clicks).set_index("id_student")


# ------------------------------------------------------------------ target construction
def test_target_day0_weighted_mean_of_future_tma_cma(hc):
    d = ds(0, hc)
    assert d.loc[1, od.TARGET] == pytest.approx(63.0)            # (80*20+60*30+70*20+50*30)/100
    assert d.loc[5, od.TARGET] == pytest.approx(71.0)            # (65*20+75*30)/50
    assert d.loc[6, od.TARGET] == pytest.approx(5170 / 70)
    assert d.loc[1, od.N_FUTURE] == 4


def test_target_day100_only_assessments_due_after_100(hc):
    d = ds(100, hc)
    assert d.loc[1, od.TARGET] == pytest.approx(58.0)            # (70*20+50*30)/50
    assert d.loc[7, od.TARGET] == pytest.approx(95.0)
    assert d.loc[1, od.N_FUTURE] == 2


def test_banked_scores_are_excluded_from_target(hc):
    assert ds(0, hc).loc[2, od.TARGET] == pytest.approx(40.0)    # banked a1=90 ignored


def test_exam_scores_never_enter_target_or_features(hc):
    tables, clicks = hc
    base = od.build_dataset(100, tables, clicks).set_index("id_student")
    t2 = {**tables, "studentAssessment": pd.concat([tables["studentAssessment"], pd.DataFrame(
        [{"id_assessment": 5, "id_student": 1, "date_submitted": 200, "is_banked": 0, "score": 0.0}])])}
    new = od.build_dataset(100, t2, clicks).set_index("id_student")
    pd.testing.assert_frame_equal(base.sort_index(), new.sort_index())


def test_zero_weights_fall_back_to_unweighted_mean(hc):
    tables, clicks = hc
    a = tables["assessments"].copy()
    a.loc[a.assessment_type != "Exam", "weight"] = 0
    d = od.build_dataset(0, {**tables, "assessments": a}, clicks).set_index("id_student")
    assert d.loc[1, od.TARGET] == pytest.approx(np.mean([80, 60, 70, 50]))


def _with_submissions(hc, rows):
    tables, clicks = hc
    extra = pd.DataFrame(rows, columns=["id_assessment", "id_student", "date_submitted", "is_banked", "score"])
    sa = pd.concat([tables["studentAssessment"], extra], ignore_index=True)
    return {**tables, "studentAssessment": sa}, clicks


def test_late_submission_of_a_future_assessment_still_counts(hc):
    tables, clicks = hc
    sa = tables["studentAssessment"].copy()
    sa.loc[(sa.id_student == 1) & (sa.id_assessment == 4), "date_submitted"] = 200   # due 150, 50 days late
    t2 = {**tables, "studentAssessment": sa}
    for day, expected in ((0, 63.0), (100, 58.0)):
        got = od.build_dataset(day, t2, clicks).set_index("id_student").loc[1, od.TARGET]
        assert got == pytest.approx(expected)


def test_future_assessment_submitted_before_T_is_target_not_feature(hc):
    d = ds(100, hc).loc[7]                          # a3 (due 120) submitted day 90, score 95
    assert d[od.TARGET] == pytest.approx(95.0)
    assert d.n_submitted == 2 and d.score_mean == 75    # features see only a1, a2


def test_zero_weight_assessment_carries_no_weight_in_a_mixed_group(hc):
    tables, clicks = hc
    a = tables["assessments"].copy()
    a.loc[a.id_assessment == 3, "weight"] = 0          # a3 now weightless, others unchanged
    got = od.build_dataset(0, {**tables, "assessments": a}, clicks).set_index("id_student").loc[1, od.TARGET]
    assert got == pytest.approx((80 * 20 + 60 * 30 + 50 * 30) / 80)                  # 61.25


def test_duplicate_submissions_are_counted_once_latest_wins(hc):
    t2, clicks = _with_submissions(hc, [(4, 1, 160, 0, 100.0), (4, 1, 140, 0, 10.0)])
    got = od.build_dataset(0, t2, clicks).set_index("id_student").loc[1]
    assert got[od.N_FUTURE] == 4                                                    # still 4 assessments
    assert got[od.TARGET] == pytest.approx((80 * 20 + 60 * 30 + 70 * 20 + 100 * 30) / 100)   # latest (day 160)


def test_target_only_includes_assessments_with_a_recorded_score(hc):
    tables, clicks = hc
    sa = tables["studentAssessment"].copy()
    sa.loc[(sa.id_student == 1) & (sa.id_assessment == 4), "score"] = np.nan        # unscored submission
    d = od.build_dataset(0, {**tables, "studentAssessment": sa}, clicks).set_index("id_student")
    assert d.loc[1, od.N_FUTURE] == 3
    assert d.loc[1, od.TARGET] == pytest.approx((80 * 20 + 60 * 30 + 70 * 20) / 70)


# ------------------------------------------------------------------ eligibility / survivorship
def test_eligibility_day0(hc):
    # student 4 registers on day 30 (after T=0) -> excluded; everyone else has a future score
    assert set(ds(0, hc).index) == {1, 2, 3, 5, 6, 7}


def test_eligibility_day100(hc):
    # 3 unregistered at day 50; 5 has no future scored assessment
    assert set(ds(100, hc).index) == {1, 2, 4, 6, 7}


# ------------------------------------------------------------------ prediction-day filtering
def test_score_features_use_only_assessments_due_and_submitted_by_T(hc):
    d = ds(100, hc)
    s1 = d.loc[1]
    assert (s1.n_due, s1.n_submitted, s1.score_mean) == (2, 2, 70)
    assert s1.score_wmean == pytest.approx(68.0)
    assert (s1.score_last, s1.score_min, s1.mean_days_early, s1.submit_rate) == (60, 60, 2.0, 1.0)
    assert d.loc[6].n_submitted == 1 and d.loc[6].score_mean == 50      # a2 submitted day 105: unknown at T
    assert d.loc[7].n_submitted == 2 and d.loc[7].score_mean == 75       # future a3 (95) submitted early: not a feature
    assert d.loc[2].n_submitted == 0 and np.isnan(d.loc[2].score_mean)   # banked score ignored


def test_click_features_ignore_clicks_after_T(hc):
    s1 = ds(100, hc).loc[1]
    assert (s1.clicks_prestart, s1.clicks_total, s1.active_days, s1.active_days_prestart) == (3, 12, 3, 1)
    assert s1.clicks_last28 == 4                                    # only day 90 is in (72, 100]
    assert (s1.clicks_forumng, s1.clicks_resource, s1.clicks_quiz) == (3, 5, 4)  # day-101 click dropped
    s2 = ds(100, hc).loc[2]
    assert (s2.clicks_total, s2.clicks_last28, s2.clicks_prestart) == (8, 6, 0)


def test_day0_features_exclude_post_start_information(hc):
    s1 = ds(0, hc).loc[1]
    assert s1.clicks_prestart == 3 and s1.clicks_total == 3
    assert s1.n_submitted == 0                                      # nothing due on/before day 0


def test_students_without_clicks_get_zero_not_nan(hc):
    d = ds(100, hc)
    assert d.loc[4].clicks_total == 0 and not d.loc[4, od.CLICK_GROUP_COLS].isna().any()


# ------------------------------------------------------------------ leakage prevention
def _perturb(tables, clicks, day):
    """Change EVERYTHING that must not be visible at `day`."""
    t = {k: v.copy() for k, v in tables.items()}
    sa = t["studentAssessment"].merge(
        t["assessments"][["id_assessment", "date", "assessment_type"]].rename(columns={"date": "due"}),
        on="id_assessment", how="left")
    hidden = (sa.due > day) | (sa.date_submitted > day) | (sa.assessment_type == "Exam")
    t["studentAssessment"].loc[hidden.values, "score"] = (
        100 - t["studentAssessment"].loc[hidden.values, "score"]).clip(1, 99).values
    t["studentInfo"]["final_result"] = "Fail"
    c = clicks.copy()
    c.loc[c.date > day, "clicks"] *= 50
    return t, c


@pytest.mark.parametrize("scenario,day", list(od.SCENARIO_DAYS.items()))
def test_perturbing_future_information_does_not_change_features(hc, scenario, day):
    tables, clicks = hc
    cols = od.all_feature_columns(scenario)
    a = od.build_dataset(day, tables, clicks).sort_values(od.KEY).reset_index(drop=True)
    t2, c2 = _perturb(tables, clicks, day)
    b = od.build_dataset(day, t2, c2).sort_values(od.KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[od.KEY + cols], b[od.KEY + cols])   # features identical
    assert not np.allclose(a[od.TARGET], b[od.TARGET])                   # ... while the target did change


def test_forbidden_columns_never_features():
    for sc in od.SCENARIO_DAYS:
        assert not set(od.all_feature_columns(sc)) & od.FORBIDDEN_FEATURES


def test_early_features_contain_no_midterm_information():
    early, mid = set(od.all_feature_columns("early")), set(od.all_feature_columns("midterm"))
    assert not early & set(od.MIDTERM_ONLY)
    assert early < mid


# ------------------------------------------------------------------ student-level splitting
def test_student_split_is_disjoint_deterministic_and_sized():
    ids = list(range(1000)) + list(range(200))                      # duplicated ids (multi-enrolment)
    tr, te = od.student_split(ids, 0.2, 42)
    assert not tr & te and len(tr | te) == 1000 and len(te) == 200
    assert (tr, te) == od.student_split(ids, 0.2, 42)
    assert te != od.student_split(ids, 0.2, 7)[1]


def test_all_enrolments_of_a_student_stay_on_one_side(hc):
    tables, clicks = hc
    tr, te = od.student_split(tables["studentInfo"].id_student, 0.4, 1)
    for day in od.SCENARIO_DAYS.values():
        d = od.build_dataset(day, tables, clicks)
        assert not set(d[d.id_student.isin(tr)].id_student) & set(d[d.id_student.isin(te)].id_student)


# ------------------------------------------------------------------ chunked click aggregation
def test_aggregate_clicks_chunked_equals_unchunked_and_filters_days(hc, tmp_path):
    tables, _ = hc
    P = dict(code_module="AAA", code_presentation="2013J")
    rows = [(1, 1, -5, 3), (1, 1, -5, 4), (1, 2, 10, 5), (1, 3, 100, 2), (1, 3, 101, 9),
            (2, 1, 0, 2), (2, 2, 50, 1), (2, 2, 50, 1), (3, 3, 7, 6)]
    csv = tmp_path / "studentVle.csv"
    pd.DataFrame([{**P, "id_student": s, "id_site": site, "date": d, "sum_click": n}
                  for s, site, d, n in rows]).to_csv(csv, index=False)
    small = od.aggregate_clicks(tables["vle"], csv, chunksize=2)
    big = od.aggregate_clicks(tables["vle"], csv, chunksize=1000)
    key = od.KEY + ["date", "group"]
    pd.testing.assert_frame_equal(small.sort_values(key).reset_index(drop=True),
                                  big.sort_values(key).reset_index(drop=True))
    assert big.date.max() <= 100                                          # day 101 never kept
    dup = big[(big.id_student == 1) & (big.date == -5)]
    assert dup.clicks.iloc[0] == 7                                         # duplicates summed, not dropped
    assert big.clicks.sum() == 3 + 4 + 5 + 2 + 2 + 1 + 1 + 6


# ------------------------------------------------------------------ preprocessing fitted on train only
def test_preprocessing_statistics_come_from_training_rows_only():
    feats = od.scenario_features("early")
    cols = od.all_feature_columns("early")
    rng = np.random.RandomState(0)
    X = pd.DataFrame({c: rng.normal(10, 1, 200) for c in feats["numeric"] + feats["log"]})
    X["clicks_prestart"] = rng.randint(0, 50, 200).astype(float)
    for c in feats["categorical"]:
        X[c] = rng.choice(["a", "b"], 200)
    X = X[cols]
    y = pd.Series(rng.normal(size=200))
    X_train, X_test = X.iloc[:150].copy(), X.iloc[150:].copy()
    X_test[feats["numeric"][0]] = 1e6                                      # test-only extreme values
    pipe = build_pipeline(__import__("sklearn.linear_model", fromlist=["x"]).LinearRegression(), feats)
    pipe.fit(X_train, y.iloc[:150])
    imp = pipe.named_steps["pre"].named_transformers_["num"].named_steps["imp"]
    assert np.allclose(imp.statistics_, X_train[feats["numeric"]].median().values)
    sc = pipe.named_steps["pre"].named_transformers_["num"].named_steps["sc"]
    assert sc.mean_[0] == pytest.approx(X_train[feats["numeric"][0]].mean())
    assert sc.mean_[0] < 100                                               # unaffected by the 1e6 test values
