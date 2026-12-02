"""UI logic (no browser): session state, submit protocol, clarification, reset, error presentation."""
import json

import pytest

from src import config
from src.agent import AdvisorAgent, AgentResult
from src.agent import state as st
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL
from src.ui import logic as ui
from tests.agent_helpers import FakeTools, ScriptedLLM, call, err_result, graph_ok, ml_ok, say


def result(status=st.COMPLETED, response="An answer.", iterations=2, tool_results=None, log=None):
    return AgentResult(status=status, response=response, iterations=iterations, log=log or [],
                       state={"tool_results": tool_results or []})


class StubAgent:
    """Stands in for AdvisorAgent: scripted AgentResults, records calls, honours the clarification flag."""
    max_iterations = 5

    def __init__(self, results):
        self.results, self.calls, self.resets, self._awaiting = list(results), [], 0, False

    @property
    def awaiting_clarification(self):
        return self._awaiting

    def ask(self, text):
        self.calls.append(text)
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        self._awaiting = r.status == st.NEEDS_CLARIFICATION
        return r

    def reset(self):
        self.resets += 1
        self._awaiting = False


def session(agent=None, **extra):
    ss = {}
    ui.init_state(ss)
    ss["agent"] = agent
    ss.update(extra)
    return ss


def send(ss, text):
    assert ui.queue_user_message(ss, text)
    return ui.process_pending(ss)


# ============================================================ session state
def test_init_state_creates_defaults_and_never_overwrites():
    ss = {}
    ui.init_state(ss)
    assert ss == {"messages": [], "agent": None, "startup_error": None, "pending_input": None, "busy": False, "services": None}
    ss["messages"].append({"x": 1})
    ss["pending_input"] = "q"
    ui.init_state(ss)                                           # every Streamlit rerun calls this
    assert ss["messages"] == [{"x": 1}] and ss["pending_input"] == "q"


def test_each_session_gets_its_own_message_list():
    a, b = {}, {}
    ui.init_state(a)
    ui.init_state(b)
    a["messages"].append(1)
    assert b["messages"] == []


def test_ensure_agent_builds_once_and_remembers_startup_errors(monkeypatch):
    built = []
    monkeypatch.setattr(ui, "build_agent", lambda: (built.append(1) or StubAgent([]), None))
    ss = session()
    first = ui.ensure_agent(ss)
    assert ui.ensure_agent(ss) is first and len(built) == 1
    monkeypatch.setattr(ui, "build_agent", lambda: (built.append(1) or None, "cannot start"))
    ss2 = session()
    assert ui.ensure_agent(ss2) is None and ui.ensure_agent(ss2) is None and len(built) == 2   # no retry loop on every rerun


# ============================================================ message handling
@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 5, ["x"]])
def test_blank_or_invalid_input_is_ignored(bad):
    ss = session(StubAgent([]))
    assert ui.queue_user_message(ss, bad) is False
    assert ss["messages"] == [] and ss["pending_input"] is None


def test_input_is_normalised_and_limited():
    ss = session(StubAgent([]))
    ui.queue_user_message(ss, "  hello \n  there   world ")
    assert ss["pending_input"] == "hello there world"
    ss2 = session(StubAgent([]))
    ui.queue_user_message(ss2, "x" * 5000)
    assert len(ss2["pending_input"]) == ui.MAX_INPUT_CHARS


def test_message_is_processed_exactly_once_and_reply_is_stored():
    agent = StubAgent([result(response="Hello student.")])
    ss = session(agent)
    msg = send(ss, "Hi")
    assert agent.calls == ["Hi"] and msg["kind"] == "answer" and msg["content"] == "Hello student."
    assert [m["role"] for m in ss["messages"]] == ["user", "assistant"] and ss["messages"][0]["content"] == "Hi"
    assert ss["pending_input"] is None and ss["busy"] is False
    assert ui.process_pending(ss) is None and agent.calls == ["Hi"]       # nothing pending: no second call


def test_duplicate_submission_while_pending_is_ignored():
    agent = StubAgent([result()])
    ss = session(agent)
    assert ui.queue_user_message(ss, "first") is True
    assert ui.queue_user_message(ss, "first") is False and ui.queue_user_message(ss, "second") is False
    assert [m["content"] for m in ss["messages"]] == ["first"]
    ui.process_pending(ss)
    assert agent.calls == ["first"]


def test_reentrant_processing_is_blocked_by_the_busy_flag():
    agent = StubAgent([result()])
    ss = session(agent, pending_input="q", busy=True)
    assert ui.process_pending(ss) is None and agent.calls == [] and ss["pending_input"] == "q"
    assert ui.queue_user_message(ss, "other") is False


def test_conversation_continues_across_messages():
    agent = StubAgent([result(response="one"), result(response="two")])
    ss = session(agent)
    send(ss, "q1")
    send(ss, "q2")
    assert [m["content"] for m in ss["messages"]] == ["q1", "one", "q2", "two"] and agent.calls == ["q1", "q2"]
    assert agent.resets == 0                                              # the UI never resets mid-conversation


# ============================================================ clarification flow
def test_clarification_is_displayed_and_the_reply_continues_the_same_request():
    agent = StubAgent([result(status=st.NEEDS_CLARIFICATION, response="Which module are you in?", iterations=1),
                       result(status=st.COMPLETED, response="Estimated.", iterations=3)])
    ss = session(agent)
    q = send(ss, "predict me")
    assert q["kind"] == "clarification" and q["content"] == "Which module are you in?"
    assert q["trace"]["status"] == st.NEEDS_CLARIFICATION and q["trace"]["decisions"] == 1
    assert ui.awaiting_clarification(ss) is True
    a = send(ss, "BBB 2014J")                                            # a plain message, handled by agent.ask
    assert agent.calls == ["predict me", "BBB 2014J"] and agent.resets == 0
    assert a["kind"] == "answer" and a["trace"]["decisions"] == 3        # counter carried over by the agent
    assert ui.awaiting_clarification(ss) is False


def test_awaiting_clarification_is_false_without_an_agent():
    assert ui.awaiting_clarification(session(None)) is False


def test_clarification_flow_with_the_real_agent_keeps_counter_and_context(tmp_path):
    from tests.agent_helpers import ask
    llm = ScriptedLLM([ask("Which module?"), call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"})), say("ok")])
    agent = AdvisorAgent(llm=llm, tools=FakeTools().specs(), log_path=None)
    ss = session(agent)
    send(ss, "predict my performance")
    assert ss["messages"][-1]["kind"] == "clarification"
    send(ss, "BBB, 2014J")
    last = ss["messages"][-1]
    assert last["kind"] == "answer" and last["trace"]["decisions"] == 3 and llm.n_decisions == 3
    assert last["trace"]["prediction"]["scenario"] == "early"


# ============================================================ new conversation
def test_new_conversation_resets_transcript_clarification_and_agent():
    agent = StubAgent([result(status=st.NEEDS_CLARIFICATION, response="Which module?")])
    ss = session(agent, startup_error=None, services={"x": 1})
    send(ss, "predict")
    assert ui.awaiting_clarification(ss)
    ui.new_conversation(ss)
    assert ss["messages"] == [] and ss["pending_input"] is None and ss["busy"] is False
    assert agent.resets == 1 and ui.awaiting_clarification(ss) is False


def test_new_conversation_cancels_a_queued_message_and_is_safe_without_an_agent():
    ss = session(None, pending_input="queued", busy=True)
    ss["messages"].append({"role": "user", "content": "queued"})
    ui.new_conversation(ss)
    assert ss["messages"] == [] and ss["pending_input"] is None
    ui.new_conversation(ss)                                              # twice is fine


def test_new_conversation_survives_an_agent_reset_failure():
    class Broken(StubAgent):
        def reset(self):
            raise RuntimeError("boom")
    ss = session(Broken([]))
    ss["messages"].append({"role": "user", "content": "x"})
    ui.new_conversation(ss)
    assert ss["messages"] == []


def test_real_agent_starts_a_fresh_request_after_new_conversation():
    from tests.agent_helpers import ask
    llm = ScriptedLLM([ask("Which module?"), say("fresh answer")])
    agent = AdvisorAgent(llm=llm, tools=FakeTools().specs(), log_path=None)
    ss = session(agent)
    send(ss, "predict")
    ui.new_conversation(ss)
    send(ss, "hello")
    assert ss["messages"][-1]["trace"]["decisions"] == 1                  # not continuing the abandoned question
    assert agent.awaiting_clarification is False


# ============================================================ error presentation
def test_agent_exception_is_shown_generically_without_details():
    secret = "password=hunter2 sk-ant-SECRET Traceback (most recent call last)"
    agent = StubAgent([RuntimeError(secret), result(response="recovered")])
    ss = session(agent)
    msg = send(ss, "hi")
    assert msg["kind"] == "error" and msg["content"] == ui.GENERIC_ERROR
    assert "hunter2" not in json.dumps(ss["messages"]) and "SECRET" not in json.dumps(ss["messages"])
    assert ss["pending_input"] is None and ss["busy"] is False
    assert send(ss, "again")["content"] == "recovered"                     # the session is still usable


def test_missing_api_key_gives_an_actionable_startup_message(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    agent, err = ui.build_agent()
    assert agent is None and "ANTHROPIC_API_KEY" in err and ".env" in err and "Restart" in err
    ss = session(None, startup_error=err)
    ui.queue_user_message(ss, "hi")
    msg = ui.process_pending(ss)
    assert msg["kind"] == "error" and "ANTHROPIC_API_KEY" in msg["content"]


def test_unexpected_startup_failure_is_generic(monkeypatch):
    def boom():
        raise RuntimeError("connection string with password=hunter2")
    monkeypatch.setattr(ui, "AdvisorAgent", boom)
    agent, err = ui.build_agent()
    assert agent is None and "hunter2" not in err and "terminal log" in err


@pytest.mark.parametrize("code,fragment", [
    ("neo4j_unavailable: cannot reach Neo4j at bolt://localhost:7687", "docker compose up -d"),
    ("neo4j_auth_failed: rejected", "NEO4J_PASSWORD"),
    ("graph_not_initialized: empty", "seed_graph.py"),
    ("collection_not_found: no db", "ingest_docs.py"),
    ("collection_empty: none", "ingest_docs.py"),
    ("embedding_error: RuntimeError: x", "internet connection"),
    ("embedding_model_mismatch: other", "--reset"),
    ("model_not_trained: models/x not found", "train_oulad_model.py"),
    ("chroma_error: ValueError: x", "ingest_docs.py"),
    ("tool_exception: KeyError: x", "terminal log"),
])
def test_infrastructure_errors_become_actionable_messages(code, fragment):
    rec = {"tool": RAG_TOOL, "result": {"status": "error", "data": None, "error": code}, "iteration": 1, "args": {}}
    issues = ui.friendly_issues([rec])
    assert len(issues) == 1 and fragment in issues[0]["message"]


def test_only_fixable_problems_are_flagged_and_duplicates_are_merged():
    def rec(tool, error):
        return {"tool": tool, "iteration": 1, "args": {}, "result": {"status": "error", "data": None, "error": error}}
    issues = ui.friendly_issues([rec(RAG_TOOL, "chroma_error: a"), rec(RAG_TOOL, "chroma_error: b"),
                                 rec(GRAPH_TOOL, "topic_not_found: x"), rec(ML_TOOL, "missing_fields: ['n_submitted']"),
                                 rec(ML_TOOL, "ungrounded_arguments: x"), rec(GRAPH_TOOL, "neo4j_unavailable: down")])
    assert [(i["tool"], i["code"]) for i in issues] == [("Study documents (RAG)", "chroma_error"),
                                                        ("Knowledge graph (Neo4j)", "neo4j_unavailable")]


@pytest.mark.parametrize("etype,fragment", [("AuthenticationError", "ANTHROPIC_API_KEY"), ("RateLimitError", "rate-limiting"),
                                            ("APIConnectionError", "internet connection"), ("NotFoundError", "LLM_MODEL"),
                                            ("WeirdError", "terminal log")])
def test_language_model_errors_get_a_hint_from_the_exception_type_only(etype, fragment):
    log = [{"action": "decide", "status": "error", "error": f"{etype}: key sk-ant-SECRET was invalid"}]
    hint = ui.llm_error_hint(log)
    assert fragment in hint and "SECRET" not in hint


def test_failed_model_call_produces_an_error_message_with_a_hint():
    log = [{"action": "decide", "status": "error", "error": "AuthenticationError: bad key"}]
    msg = ui.message_from_result(AgentResult(st.ERROR, "I could not get a decision from the language model.", 1, [], log, {"tool_results": []}), 5)
    assert msg["kind"] == "error" and msg["trace"] is None and "ANTHROPIC_API_KEY" in msg["issues"][0]["message"]


# ============================================================ execution trace
def real_result(tmp_path, script, fake=None, text="BBB 2014J question"):
    llm = ScriptedLLM(script)
    agent = AdvisorAgent(llm=llm, tools=(fake or FakeTools()).specs(), log_path=None)
    return agent.ask(text), agent


def test_trace_summarises_tools_sources_graph_and_prediction(tmp_path):
    r, agent = real_result(tmp_path, [call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"}),
                                          ("search_knowledge_base", {"query": "plan the week"}),
                                          ("query_knowledge_graph", {"query_type": "prerequisites", "name": "Machine Learning Concepts"})),
                                      say("ok")])
    t = ui.build_trace(r, agent.max_iterations)
    assert (t["decisions"], t["max_decisions"], t["status"]) == (2, 5, st.COMPLETED)
    assert [(x["tool"], x["status"]) for x in t["tools"]] == [("Performance prediction (ML)", "ok"), ("Study documents (RAG)", "ok"),
                                                              ("Knowledge graph (Neo4j)", "ok")]
    assert t["tools"][1]["input"] == "plan the week" and t["tools"][2]["input"] == "prerequisites: Machine Learning Concepts"
    assert t["sources"][0]["source"] == "time_management_and_planning.md" and t["sources"][0]["similarity"] == 0.61
    assert "NumPy Arrays -> Pandas DataFrames -> Machine Learning Concepts   (prerequisite, distance 2)" in t["graph"]
    assert t["prediction"]["scenario"] == "early" and t["prediction"]["value"] == 73.03 and t["sample_content"] is True
    assert any(s.startswith("#1 decide") for s in t["steps"])
    json.dumps(t)                                                          # plain data: safe in session state


def test_execution_details_match_the_real_execution_log(tmp_path):
    """Audit: what the UI shows must be exactly what the agent logged and executed."""
    llm = ScriptedLLM([call((RAG_TOOL, {"query": "plan the week"}), (GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts"})),
                       call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"})), say("ok")])
    log_file = tmp_path / "log.jsonl"
    agent = AdvisorAgent(llm=llm, tools=FakeTools().specs(), log_path=log_file)
    r = agent.ask("BBB 2014J: study tips, prerequisites and a prediction")
    trace = ui.build_trace(r, agent.max_iterations)
    entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    calls = [e for e in entries if e["action"] == "tool_call"]
    assert [(t["iteration"], t["status"]) for t in trace["tools"]] == [(e["iteration"], e["status"]) for e in calls]
    assert [t["tool"] for t in trace["tools"]] == [ui.TOOL_LABELS[e["tool"]] for e in calls]
    assert trace["decisions"] == max(e["iteration"] for e in entries if e["action"] == "decide") == llm.n_decisions == 3
    assert trace["steps"] == [f"#{e['iteration']} {e['action']}" + (f" {e['tool']}" if e["tool"] else "") + f" [{e['status']}]"
                              for e in entries]
    rag_logged = next(e for e in calls if e["tool"] == RAG_TOOL)["tool_output"]["results"]
    assert [(s["source"], s["chunk_id"], s["similarity"]) for s in trace["sources"]] == \
           [(x["source"], x["chunk_id"], x["similarity"]) for x in rag_logged]
    ml_logged = next(e for e in calls if e["tool"] == ML_TOOL)["tool_output"]
    assert trace["prediction"]["value"] == ml_logged["predicted_future_assessment_performance"]
    graph_logged = next(e for e in calls if e["tool"] == GRAPH_TOOL)["tool_output"]["prerequisites"]
    assert all(name in " ".join(trace["graph"]) for name in graph_logged)


def test_trace_lists_failed_tools_with_only_the_error_code(tmp_path):
    fake = FakeTools(rag=err_result("chroma_error: database at /private/path/x is locked"))
    r, agent = real_result(tmp_path, [call(("search_knowledge_base", {"query": "q"})), say("sorry")], fake)
    t = ui.build_trace(r, 5)
    assert t["tools"][0]["status"] == "error" and t["tools"][0]["error"] == "chroma_error"
    assert "/private/path" not in json.dumps(t) and t["sources"] == [] and t["sample_content"] is False


def test_trace_for_an_answer_without_tools(tmp_path):
    r, agent = real_result(tmp_path, [say("Hello!")], text="Hi")
    t = ui.build_trace(r, 5)
    assert t["tools"] == [] and t["decisions"] == 1 and t["prediction"] is None and t["sample_content"] is False


def test_trace_contains_no_reasoning_or_prompts(tmp_path):
    r, agent = real_result(tmp_path, [call(("search_knowledge_base", {"query": "q"})), say("final")])
    blob = json.dumps(ui.build_trace(r, 5))
    assert "Decision 1 of 5" not in blob and "RULES" not in blob and "ground every" not in blob.lower()


def test_graph_relationship_lines_for_each_query_type():
    def rec(data):
        return {"tool": GRAPH_TOOL, "iteration": 1, "args": {}, "result": {"status": "ok", "data": data, "error": None}}
    topic = {"name": "Perceptron"}
    lines = ui.graph_relationships([
        rec({"topic": topic, "related": [{"name": "X", "relationship": "RELATED_TO"}]}),
        rec({"topic": topic, "resources": [{"name": "R", "rank": 1, "type": "tutorial", "level": "beginner"}]}),
        rec({"topic": topic, "dependents": [{"path": ["Perceptron", "MLP"], "distance": 1}]}),
        rec({"scope": {"name": "Statistics"}, "topics": [{"name": "Probability Basics", "subject": "Statistics", "difficulty": 2}]}),
        rec({"results": [{"label": "Skill", "name": "Matrix Computation"}]})])
    assert lines == ["Perceptron -- X   (RELATED_TO)", "Perceptron -> R   (RECOMMENDS, rank 1, tutorial, beginner)",
                     "Perceptron -> MLP   (dependent, distance 1)", "Statistics -> Probability Basics   (Statistics, difficulty 2)",
                     "Skill: Matrix Computation"]


def test_message_for_a_limit_reached_answer_is_still_an_answer(tmp_path):
    msg = ui.message_from_result(result(status=st.LIMIT_REACHED, response="Partial.", iterations=5), 5)
    assert msg["kind"] == "answer" and msg["trace"]["decisions"] == 5 and msg["trace"]["status"] == st.LIMIT_REACHED


def test_safe_markdown_escapes_dollar_signs():
    assert ui.safe_markdown("costs $5 and $10") == "costs \\$5 and \\$10"


# ============================================================ service check
def patch_services(monkeypatch, *, key="sk-ant-SECRET-123", neo4j_ok=True, chroma_ok=True, models=True, tmp_path=None):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", key)
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    if models:
        for s in ("early", "midterm"):
            (tmp_path / f"oulad_{s}.joblib").write_bytes(b"x")
    monkeypatch.setattr(ui.rag_tool, "get_collection_stats", lambda *a, **k: (
        {"status": "ok", "error": None, "data": {"n_documents": 7, "n_chunks": 19}} if chroma_ok
        else {"status": "error", "data": None, "error": "collection_not_found: no db"}))
    monkeypatch.setattr(ui.graph_tool, "check_connection", lambda *a, **k: (
        {"status": "ok", "error": None, "data": {}} if neo4j_ok else {"status": "error", "data": None,
                                                                     "error": "neo4j_unavailable: cannot reach Neo4j at bolt://x"}))
    monkeypatch.setattr(ui.graph_tool, "get_graph_schema", lambda *a, **k: {"status": "ok", "error": None, "data": {"total_nodes": 120, "total_relationships": 247}})


def test_service_status_all_ready(monkeypatch, tmp_path):
    patch_services(monkeypatch, tmp_path=tmp_path)
    s = ui.service_status()
    assert all(v["ok"] for v in s.values()) and set(s) == {"Language model", "Prediction models", "Study documents (ChromaDB)",
                                                           "Knowledge graph (Neo4j)"}
    assert "120 nodes" in s["Knowledge graph (Neo4j)"]["detail"] and "19 passages" in s["Study documents (ChromaDB)"]["detail"]
    assert "SECRET" not in json.dumps(s)                                   # reports presence, never the key


def test_service_status_reports_every_problem_with_a_fix(monkeypatch, tmp_path):
    patch_services(monkeypatch, key="", neo4j_ok=False, chroma_ok=False, models=False, tmp_path=tmp_path)
    s = ui.service_status()
    assert not any(v["ok"] for v in s.values())
    assert "ANTHROPIC_API_KEY" in s["Language model"]["fix"] and "train_oulad_model.py" in s["Prediction models"]["fix"]
    assert "ingest_docs.py" in s["Study documents (ChromaDB)"]["fix"] and "docker compose up -d" in s["Knowledge graph (Neo4j)"]["fix"]
    assert "bolt://" not in json.dumps(s)                                  # only the error code, not connection details


def test_service_status_detects_an_unseeded_graph(monkeypatch, tmp_path):
    patch_services(monkeypatch, tmp_path=tmp_path)
    monkeypatch.setattr(ui.graph_tool, "get_graph_schema", lambda *a, **k: {"status": "error", "data": None, "error": "graph_not_initialized: x"})
    v = ui.service_status()["Knowledge graph (Neo4j)"]
    assert v["ok"] is False and "seed_graph.py" in v["fix"]


# ============================================================ text content
def test_limitations_and_sample_notices_are_explicit():
    assert "not final course grades" in ui.PREDICTION_LIMITS and "do not predict withdrawal" in ui.PREDICTION_LIMITS
    assert "sample demonstration content" in ui.SAMPLE_NOTICE
    assert "not saved" in ui.MEMORY_NOTICE and "restarts" in ui.MEMORY_NOTICE
    assert "persist" not in ui.MEMORY_NOTICE.lower() or "not" in ui.MEMORY_NOTICE.lower()
    assert len(ui.EXAMPLES) >= 5 and all(isinstance(e, str) and e for e in ui.EXAMPLES)
