"""Synthetic OULAD-shaped data for fast, deterministic tests (no real data needed)."""
from pathlib import Path

import numpy as np
import pandas as pd

NA = np.nan


def handcrafted() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Tiny dataset with hand-computed expectations. Module AAA, presentation 2013J.

    Assessments: 1 TMA due 20 (w20), 2 TMA due 60 (w30), 3 TMA due 120 (w20),
                 4 CMA due 150 (w30), 5 Exam (no date, w100).
    """
    P = dict(code_module="AAA", code_presentation="2013J")
    courses = pd.DataFrame([{**P, "module_presentation_length": 240}])
    assessments = pd.DataFrame([
        {**P, "id_assessment": 1, "assessment_type": "TMA", "date": 20, "weight": 20},
        {**P, "id_assessment": 2, "assessment_type": "TMA", "date": 60, "weight": 30},
        {**P, "id_assessment": 3, "assessment_type": "TMA", "date": 120, "weight": 20},
        {**P, "id_assessment": 4, "assessment_type": "CMA", "date": 150, "weight": 30},
        {**P, "id_assessment": 5, "assessment_type": "Exam", "date": NA, "weight": 100},
    ])
    vle = pd.DataFrame([{"id_site": 1, **P, "activity_type": "forumng", "week_from": NA, "week_to": NA},
                        {"id_site": 2, **P, "activity_type": "resource", "week_from": NA, "week_to": NA},
                        {"id_site": 3, **P, "activity_type": "quiz", "week_from": NA, "week_to": NA}])
    ids = [1, 2, 3, 4, 5, 6, 7]
    info = pd.DataFrame([{**P, "id_student": i, "gender": "F", "region": "London Region",
                          "highest_education": "A Level or Equivalent", "imd_band": "20-30%",
                          "age_band": "0-35", "num_of_prev_attempts": 0, "studied_credits": 60,
                          "disability": "N", "final_result": "Pass"} for i in ids])
    reg = pd.DataFrame([{**P, "id_student": i, "date_registration": -10.0,
                         "date_unregistration": NA} for i in ids])
    reg.loc[reg.id_student == 3, "date_unregistration"] = 50.0   # withdrew at day 50
    reg.loc[reg.id_student == 4, "date_registration"] = 30.0     # registered after start
    sa_rows = [
        # student 1: all four scored, on time
        (1, 1, 18, 0, 80), (2, 1, 58, 0, 60), (3, 1, 118, 0, 70), (4, 1, 149, 0, 50),
        # student 2: banked a1 (must be ignored), a3 scored 40
        (1, 2, 5, 1, 90), (3, 2, 100, 0, 40),
        # student 3: only a1 (withdrew day 50)
        (1, 3, 15, 0, 70),
        # student 4: late registrant, future work only
        (3, 4, 119, 0, 55),
        # student 5: past work only, nothing in the future
        (1, 5, 19, 0, 65), (2, 5, 59, 0, 75),
        # student 6: a2 (due 60) submitted late on day 105 -> not known at T=100
        (1, 6, 18, 0, 50), (2, 6, 105, 0, 99), (3, 6, 119, 0, 60),
        # student 7: submitted FUTURE a3 early on day 90 -> target only, never a feature
        (1, 7, 10, 0, 70), (2, 7, 55, 0, 80), (3, 7, 90, 0, 95),
    ]
    sa = pd.DataFrame(sa_rows, columns=["id_assessment", "id_student", "date_submitted",
                                         "is_banked", "score"])
    tables = {"courses": courses, "assessments": assessments, "vle": vle, "studentInfo": info,
              "studentRegistration": reg, "studentAssessment": sa}
    c = [(1, -5, "forumng", 3), (1, 10, "resource", 5), (1, 90, "quiz", 4), (1, 101, "forumng", 7),
         (2, 0, "resource", 2), (2, 99, "forumng", 6)]
    clicks = pd.DataFrame([{**P, "id_student": s, "date": d, "group": g, "clicks": n}
                           for s, d, g, n in c])
    return tables, clicks


def write_synthetic_oulad(path: Path, n: int = 700, seed: int = 0) -> Path:
    """Write 7 OULAD-format CSVs with learnable structure (future score ~ past score)."""
    rng = np.random.RandomState(seed)
    path.mkdir(parents=True, exist_ok=True)
    pres = [("AAA", "2013J"), ("AAA", "2014J"), ("BBB", "2013B"), ("BBB", "2014B")]
    courses = pd.DataFrame([{"code_module": m, "code_presentation": p, "module_presentation_length": 250}
                            for m, p in pres])
    arows, k = [], 1
    for m, p in pres:
        for typ, d, w in [("TMA", 15, 25), ("TMA", 50, 25), ("TMA", 90, 25), ("TMA", 140, 25), ("Exam", NA, 100)]:
            arows.append({"code_module": m, "code_presentation": p, "id_assessment": k,
                          "assessment_type": typ, "date": d, "weight": w})
            k += 1
    assessments = pd.DataFrame(arows)
    vle = pd.DataFrame([{"id_site": i, "code_module": m, "code_presentation": p,
                         "activity_type": a, "week_from": NA, "week_to": NA}
                        for i, ((m, p), a) in enumerate(
                            [(x, a) for x in pres for a in ("forumng", "resource", "quiz")], start=1)])
    info, reg, sa, vrows = [], [], [], []
    for i in range(1, n + 1):
        m, p = pres[rng.randint(len(pres))]
        ability = rng.normal(70, 12)
        info.append({"code_module": m, "code_presentation": p, "id_student": i,
                     "gender": rng.choice(["M", "F"]), "region": rng.choice(["London Region", "Wales"]),
                     "highest_education": rng.choice(["A Level or Equivalent", "Lower Than A Level"]),
                     "imd_band": rng.choice(["0-10%", "20-30%", "90-100%", None]),
                     "age_band": rng.choice(["0-35", "35-55"]), "num_of_prev_attempts": rng.randint(0, 3),
                     "studied_credits": int(rng.choice([30, 60, 90])), "disability": "N",
                     "final_result": "Pass"})
        unreg = float(rng.randint(10, 200)) if rng.rand() < 0.15 else NA
        reg.append({"code_module": m, "code_presentation": p, "id_student": i,
                    "date_registration": float(rng.randint(-60, 5)), "date_unregistration": unreg})
        for a in assessments[(assessments.code_module == m) & (assessments.code_presentation == p)
                             & (assessments.assessment_type == "TMA")].itertuples():
            if rng.rand() < 0.9:
                sa.append({"id_assessment": a.id_assessment, "id_student": i,
                           "date_submitted": int(a.date - rng.randint(0, 5)), "is_banked": 0,
                           "score": float(np.clip(ability + rng.normal(0, 8), 0, 100))})
        for day in rng.choice(np.arange(-20, 200), size=rng.randint(3, 25), replace=False):
            vrows.append({"code_module": m, "code_presentation": p, "id_student": i,
                          "id_site": int(vle[(vle.code_module == m) & (vle.code_presentation == p)].id_site.iloc[rng.randint(3)]),
                          "date": int(day), "sum_click": int(rng.randint(1, 20))})
    for name, df in {"courses": courses, "assessments": assessments, "vle": vle,
                     "studentInfo": pd.DataFrame(info), "studentRegistration": pd.DataFrame(reg),
                     "studentAssessment": pd.DataFrame(sa), "studentVle": pd.DataFrame(vrows)}.items():
        df.to_csv(path / f"{name}.csv", index=False)
    return path
