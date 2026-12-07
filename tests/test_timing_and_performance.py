"""Timing instrumentation, parallel tool execution, the cacheable prompt prefix, warm-up and session isolation.

Categories: the span/summary tests are OFFLINE (no services); the agent tests use a SIMULATED (scripted) LLM with canned
tool results that sleep, so they prove the scheduling and the bookkeeping, NOT real model or database speed. Real
latency is measured separately with the live model (docs/performance.md).
"""
import json
import threading
import time

import pytest
from langchain_core.messages import AIMessage

from src import timing
from src.agent import AdvisorAgent, state as st
from src.agent.llm import AgentConfigError, _keep_alive
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL
from src.ui import logic as ui
from tests.agent_helpers import FakeTools, ScriptedLLM, call, graph_ok, ml_ok, rag_ok, say

FIELDS = {"operation", "start", "end", "duration_ms", "success", "run_id", "detail"}


# ---------------------------------------------------------------- spans (offline)
def test_a_span_records_name_start_end_duration_success_and_run_id():
    with timing.collect("run1") as spans:
        with timing.span("x.work", rows=3):
            time.sleep(0.02)
    (s,) = spans
    assert FIELDS == set(s) and s["operation"] == "x.work" and s["run_id"] == "run1" and s["success"] is True
    assert s["duration_ms"] >= 15 and s["detail"] == {"rows": 3} and s["start"] < s["end"]


def test_a_failing_block_is_marked_failed_and_the_exception_is_not_swallowed():
    with timing.collect("r") as spans:
        with pytest.raises(ValueError):
            with timing.span("x.fail"):
                raise ValueError("boom")
    assert spans[0]["success"] is False and spans[0]["operation"] == "x.fail"


def test_spans_outside_a_collection_cost_nothing_and_do_not_fail():
    with timing.span("x.alone") as detail:
        detail["k"] = 1                                         # the independent tools run without any collector
    timing.record("x.rec", 0.0, 1.0)                            # no-op


def test_parallel_spans_report_wall_time_as_the_union_not_the_sum():
    spans = []
    with timing.collect("r") as spans:
        def work():
            with timing.span("tool.a"):
                time.sleep(0.2)
        import contextvars
        threads = [threading.Thread(target=contextvars.copy_context().run, args=(work,)) for _ in range(3)]
        [t.start() for t in threads]; [t.join() for t in threads]
    op = timing.summarize(spans, 250)["operations"]["tool.a"]
    assert op["count"] == 3 and op["sum_ms"] >= 550 and op["wall_ms"] < 400      # 3 overlapping 200 ms spans
    assert op["failed"] == 0


def test_summary_of_sequential_spans_adds_up():
    spans = [timing.make_span("a", 100.0, 100.5), timing.make_span("a", 101.0, 101.25)]
    op = timing.summarize(spans, 1500)["operations"]["a"]
    assert op["sum_ms"] == 750 and op["wall_ms"] == 750


# ---------------------------------------------------------------- the agent records them (simulated LLM)
def make(tmp_path, script, fake=None, **kw):
    llm = ScriptedLLM(script)
    fake = fake or FakeTools()
    return AdvisorAgent(llm=llm, tools=fake.specs(), log_path=tmp_path / "agent_runs.jsonl", **kw), llm, fake


def test_every_request_has_spans_for_the_required_operations(tmp_path):
    agent, _, _ = make(tmp_path, [call((RAG_TOOL, {"query": "q"})), say("done")])
    r = agent.ask("study tips")
    ops = [s["operation"] for s in r.timings]
    for needed in ("request.init", "llm.decision", "agent.execute_tools", f"tool.{RAG_TOOL}", "agent.finalize", "request.total"):
        assert needed in ops, needed
    assert all(FIELDS == set(s) and s["run_id"] == r.state["run_id"] for s in r.timings)
    assert ops.count("llm.decision") == 2                       # one generation per decision
    summary = r.timing_summary
    assert summary["total_ms"] >= summary["operations"]["llm.decision"]["sum_ms"] + 0
    assert summary["operations"]["request.total"]["count"] == 1


def test_ollama_numbers_are_copied_into_the_decision_span_and_nothing_else(tmp_path):
    meta = {"load_duration": 2_000_000_000, "prompt_eval_count": 1900, "prompt_eval_duration": 50_000_000_000,
            "eval_count": 32, "eval_duration": 6_000_000_000, "total_duration": 58_000_000_000}
    msg = AIMessage(content="hello", response_metadata=meta)
    agent, _, _ = make(tmp_path, [msg])
    r = agent.ask("hi")
    d = next(s for s in r.timings if s["operation"] == "llm.decision")["detail"]
    assert d["load_ms"] == 2000 and d["prompt_tokens"] == 1900 and d["prompt_eval_ms"] == 50000
    assert d["generated_tokens"] == 32 and d["generate_ms"] == 6000 and d["tokens_per_second"] == pytest.approx(5.33, abs=0.01)
    assert "hello" not in json.dumps(r.timings)                 # answers and prompts are never stored in spans


def test_a_failed_model_call_is_a_failed_span(tmp_path):
    agent, _, _ = make(tmp_path, [RuntimeError("down")])
    r = agent.ask("hi")
    llm = next(s for s in r.timings if s["operation"] == "llm.decision")
    assert llm["success"] is False and llm["detail"]["error"] == "RuntimeError"
    assert next(s for s in r.timings if s["operation"] == "request.total")["success"] is False


def test_timings_are_written_to_their_own_file_not_to_the_iteration_log(tmp_path):
    agent, _, _ = make(tmp_path, [call((RAG_TOOL, {"query": "q"})), say("done")])
    agent.ask("study tips")
    iteration_log = [json.loads(x) for x in (tmp_path / "agent_runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "timing" not in {e["action"] for e in iteration_log}
    (line,) = (tmp_path / "agent_timings.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(line)
    assert entry["action"] == "timing" and entry["tool_output"]["total_ms"] > 0 and len(entry["spans"]) >= 6


def test_timings_of_a_clarified_request_cover_only_the_current_turn(tmp_path):
    agent, _, _ = make(tmp_path, [call(("ask_user", {"question": "Which module?"})), call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"})), say("ok")])
    r1 = agent.ask("Predict my performance")
    r2 = agent.ask("BBB 2014J")
    assert [s["operation"] for s in r1.timings].count("llm.decision") == 1
    assert [s["operation"] for s in r2.timings].count("llm.decision") == 2      # decisions 2 and 3, not 1-3 again
    assert r2.state["run_id"] == r1.state["run_id"]


# ---------------------------------------------------------------- parallel tool execution (simulated tools that sleep)
def slow(result, seconds=0.4):
    def f(args):
        time.sleep(seconds)
        return result
    return f


def test_two_tools_of_one_decision_run_in_parallel_and_keep_their_order(tmp_path):
    fake = FakeTools(ml=slow(ml_ok()), rag=slow(rag_ok()))
    agent, llm, _ = make(tmp_path, [call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"}), (RAG_TOOL, {"query": "q"})), say("ok")], fake)
    t = time.perf_counter()
    r = agent.ask("I am in BBB 2014J. Predict my performance and give me study tips.")
    elapsed = time.perf_counter() - t
    assert [c["tool"] for c in r.tool_calls] == [ML_TOOL, RAG_TOOL]               # order of the calls is preserved
    assert elapsed < 0.75                                                         # 0.4 + 0.4 sequentially would be >= 0.8
    ops = r.timing_summary["operations"]
    assert ops[f"tool.{ML_TOOL}"]["sum_ms"] >= 350 and ops[f"tool.{RAG_TOOL}"]["sum_ms"] >= 350
    assert ops["agent.execute_tools"]["wall_ms"] < ops[f"tool.{ML_TOOL}"]["sum_ms"] + ops[f"tool.{RAG_TOOL}"]["sum_ms"] - 300
    # evidence of both is still collected and separate
    assert "Prediction (early" in r.response and "Document:" in r.response
    # the tool messages fed back to the model follow the order of the calls too
    names = [m.name for m in llm.decision_inputs[1] if m.type == "tool"]
    assert names == [ML_TOOL, RAG_TOOL]


def test_a_failing_tool_does_not_stop_its_parallel_neighbour(tmp_path):
    def boom(_):
        raise RuntimeError("tool crashed")
    fake = FakeTools(rag=boom)
    agent, _, _ = make(tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "X"}), (RAG_TOOL, {"query": "q"})), say("ok")], fake)
    r = agent.ask("graph and docs")
    assert [c["status"] for c in r.tool_calls] == ["ok", "error"]
    failed = next(s for s in r.timings if s["operation"] == f"tool.{RAG_TOOL}")
    assert failed["detail"]["status"] == "error"
    assert "tool_exception" in r.response and "Graph, prerequisites" in r.response


def test_one_tool_runs_without_a_thread_pool(tmp_path):
    seen = []
    fake = FakeTools(rag=lambda a: (seen.append(threading.current_thread().name), rag_ok())[1])
    agent, _, _ = make(tmp_path, [call((RAG_TOOL, {"query": "q"})), say("ok")], fake)
    agent.ask("tips")
    assert seen and not seen[0].startswith("tool")


# ---------------------------------------------------------------- cacheable prompt prefix
def test_the_system_prompt_and_the_message_prefix_are_identical_between_decisions(tmp_path):
    agent, llm, _ = make(tmp_path, [call((RAG_TOOL, {"query": "q1"})), call((RAG_TOOL, {"query": "q2"})), say("end")])
    agent.ask("study tips")
    d1, d2, d3 = llm.decision_inputs
    assert d1[0].content == d2[0].content == d3[0].content                        # nothing changes in the system prompt
    # each decision's input extends the previous one (except for the trailing note), so a server can reuse the prefix
    assert d2[:len(d1) - 1] == d1[:-1] and d3[:len(d2) - 1] == d2[:-1]


# ---------------------------------------------------------------- keep-alive and warm-up
@pytest.mark.parametrize("raw, expected", [("30m", "30m"), ("1h", "1h"), ("90s", "90s"), ("-1", -1), ("0", 0), ("", "30m")])
def test_keep_alive_values(raw, expected):
    assert _keep_alive(raw) == expected


@pytest.mark.parametrize("bad", ["soon", "5 minutes", "m5"])
def test_invalid_keep_alive_is_a_clear_configuration_error(bad):
    with pytest.raises(AgentConfigError, match="OLLAMA_KEEP_ALIVE"):
        _keep_alive(bad)


def test_warm_up_never_raises_and_does_not_touch_the_conversation(tmp_path):
    agent, llm, _ = make(tmp_path, [say("hi")])
    r = agent.warm_up()
    assert r["ok"] is True and agent.state is None and agent._history == []
    bad, _, _ = make(tmp_path, [RuntimeError("server down")])
    out = bad.warm_up()
    assert out["ok"] is False and out["error"] == "RuntimeError"


# ---------------------------------------------------------------- Streamlit resources and session isolation
def test_each_session_gets_its_own_agent_and_conversation(monkeypatch):
    made = []
    monkeypatch.setattr(ui, "build_agent", lambda: (made.append(object()) or made[-1], None))
    a, b = {}, {}
    ui.init_state(a); ui.init_state(b)
    agent_a, agent_b = ui.ensure_agent(a), ui.ensure_agent(b)
    assert agent_a is not agent_b and ui.ensure_agent(a) is agent_a              # one per session, reused on every rerun
    a["messages"].append({"role": "user", "content": "private"})
    assert b["messages"] == []                                                    # nothing is shared between sessions


def test_the_shared_warm_up_runs_once_per_process_and_never_raises(monkeypatch):
    monkeypatch.setitem(ui._PREWARM, "started", False)
    monkeypatch.setitem(ui._PREWARM, "result", None)
    for name in ("_warm_ml", "_warm_neo4j", "_warm_embedder"):
        monkeypatch.setattr(ui, name, lambda: None)
    ran = []

    class A:
        def warm_up(self):
            ran.append(1)
            raise RuntimeError("model server down")                              # a failing step is recorded, not raised
    assert ui.prewarm_resources(A()) is True and ui.prewarm_resources(A()) is False
    for _ in range(100):
        if ui._PREWARM["result"]:
            break
        time.sleep(0.05)
    steps = ui._PREWARM["result"]["steps"]
    assert ran == [1] and steps["language_model"]["ok"] is False and steps["ml_models"]["ok"] is True


def test_ensure_agent_starts_the_warm_up_only_when_asked(monkeypatch):
    started = []
    monkeypatch.setattr(ui, "build_agent", lambda: (object(), None))
    monkeypatch.setattr(ui, "prewarm_resources", lambda agent: started.append(agent))
    ui.ensure_agent({}, prewarm=False)
    assert started == []
    ui.ensure_agent({}, prewarm=True)
    assert len(started) == 1
