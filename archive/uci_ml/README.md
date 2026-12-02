# Archived: UCI Student Performance ML tool

This is the **first** ML tool (UCI Student Performance, math file, 395 rows, target `G3`).
It was replaced by the OULAD-based tool (`src/tools/oulad_ml_tool.py`) because the dataset
is small and its prediction is dominated by the earlier-period grades `G1`/`G2`.

Files are preserved exactly as they were (byte-identical, SHA-256 verified when moved):

| File | Original location |
|---|---|
| `ml_tool.py` | `src/tools/ml_tool.py` |
| `train_model.py` | `scripts/train_model.py` |
| `test_ml_tool.py` | `tests/test_ml_tool.py` |
| `models/model.joblib`, `models/metrics.json` | `models/` |
| `data/student-mat.csv` | `data/raw/student-mat.csv` |

Reference results (random forest, held-out test set): MAE 1.10, RMSE 1.84, R² 0.83 on the 0-20 `G3` scale.

The archived code is **not part of the application**: nothing in `src/`, `scripts/` or `tests/`
imports it, and pytest does not collect it (`pytest.ini`). To run it again, copy the files
back to their original locations.
