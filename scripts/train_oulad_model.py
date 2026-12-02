"""Train both OULAD scenarios: python scripts/train_oulad_model.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.oulad_ml_tool import train_models  # noqa: E402

if __name__ == "__main__":
    m = train_models()
    print(json.dumps(m["split"], indent=1))
    for name, s in m["scenarios"].items():
        print(name, {k: s[k] for k in ("prediction_day", "n_rows_train", "n_rows_test")})
        print(json.dumps(s["results"], indent=1))
