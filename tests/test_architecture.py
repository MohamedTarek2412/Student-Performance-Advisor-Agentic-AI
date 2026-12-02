"""The active application must depend only on the OULAD ML implementation."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACTIVE = [p for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py")] + [ROOT / "app.py"]
FORBIDDEN = [r"archive", r"uci_ml", r"student-mat", r"(?<!oulad_)\bml_tool\b", r"MODEL_PATH"]


def test_active_code_does_not_reference_archived_uci_tool():
    hits = []
    for path in ACTIVE:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for pat in FORBIDDEN:
            if re.search(pat, text):
                hits.append(f"{path.relative_to(ROOT)}: {pat}")
    assert not hits, hits


def test_archived_uci_files_are_outside_active_directories():
    assert (ROOT / "archive" / "uci_ml" / "ml_tool.py").exists()
    assert not (ROOT / "src" / "tools" / "ml_tool.py").exists()
    assert not (ROOT / "scripts" / "train_model.py").exists()
    assert not (ROOT / "tests" / "test_ml_tool.py").exists()
