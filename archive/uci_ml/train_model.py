"""Train and save the regression model: python scripts/train_model.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.ml_tool import train_model  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(train_model()["results"], indent=2))
