"""The committed sample execution log (logs/samples/) is well-formed, sanitized and honestly labelled."""
import json
import re
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent.parent / "logs" / "samples" / "live_qwen2.5-3b_agent_runs.jsonl"
FIELDS = {"timestamp", "run_id", "iteration", "action", "tool", "tool_input", "tool_output", "status", "error", "summary"}


def rows():
    return [json.loads(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_every_entry_has_the_required_fields_and_valid_values():
    data = rows()
    assert len(data) >= 20
    for r in data:
        assert FIELDS <= set(r), r
        assert 1 <= r["iteration"] <= 5 and r["action"] in {"decide", "tool_call", "ask_user", "finalize"}


def test_runs_stay_within_five_decisions_and_tool_calls_have_input_and_output():
    by_run: dict[str, list[dict]] = {}
    for r in rows():
        by_run.setdefault(r["run_id"], []).append(r)
    assert len(by_run) == 4
    for run in by_run.values():
        assert max(r["iteration"] for r in run) <= 5
        assert [r["iteration"] for r in run] == sorted(r["iteration"] for r in run)
    calls = [r for r in rows() if r["action"] == "tool_call"]
    assert calls and all(r["tool"] and r["tool_input"] and r["tool_output"] for r in calls)


def test_the_injected_call_and_the_canned_search_are_labelled():
    notes = [r["sample_note"] for r in rows() if "sample_note" in r]
    assert any("INJECTED" in n for n in notes) and any("CANNED" in n for n in notes)


def test_no_secrets_or_personal_data():
    text = SAMPLE.read_text(encoding="utf-8")
    assert not re.search(r"AIza|sk-ant|@[\w-]+\.\w+|Bearer |[A-Za-z]:\\Users", text)
