"""Phase 1: schemas and logging utilities."""
import json

from src import schemas
from src.logging_utils import make_log_entry, write_log_entry


def test_ok_envelope():
    r = schemas.ok({"x": 1})
    assert r == {"status": "ok", "data": {"x": 1}, "error": None}


def test_error_envelope():
    r = schemas.error("missing_fields: ['a']")
    assert r["status"] == "error" and r["data"] is None and r["error"].startswith("missing_fields")


def test_log_entry_has_required_fields():
    e = make_log_entry("r1", 1, "tool_call", tool="ml", tool_input={"a": 1})
    for key in ("iteration", "action", "tool", "tool_input", "tool_output", "status", "error"):
        assert key in e


def test_write_log_entry(tmp_path):
    p = tmp_path / "log.jsonl"
    write_log_entry(make_log_entry("r1", 1, "answer"), p)
    assert json.loads(p.read_text().splitlines()[0])["run_id"] == "r1"
