"""'The topic exists but has no prerequisites' must never be reported as 'the topic does not exist'.

Bug found with the real model and the real Neo4j: asking for everything the graph knows about the topic "Python Basics",
the model used the query type `topics_covered` (meant for subjects and courses). That failed with `scope_not_found`, and the
agent's own question wrongly said "The knowledge graph has no topic called 'Python Basics'" although the topic exists.
Separately, a successful result with an empty relationship list (`n_results: 0`) did not say in words that the topic was found.

SIMULATED tests: scripted model and canned/monkeypatched tool results (the code under test - adapters, evidence, routing - is
real). The real-database counterparts are in tests/test_graph_tool.py and tests/test_agent_integration.py.
"""
import json

import pytest
from langchain_core.messages import ToolMessage

from src.agent import AdvisorAgent, state as st
from src.agent.final import evidence_lines, unsupported_claims
from src.agent.tools import GRAPH_TOOL, ToolConfig, build_tools, compact_for_llm, error_kind, run_tool, summarize_output
from src.schemas import error, ok
from src.tools import graph_tool
from src.ui import logic as ui
from tests.agent_helpers import FakeTools, ScriptedLLM, call, graph_ok, say

PB = {"id": "topic-python-basics", "name": "Python Basics", "difficulty": 1, "subject": "Python Programming",
      "description": "Variables, numeric and text types, operators, and basic input and output.", "skills": ["Writing Python Code"]}
NOTE_EMPTY = "The topic 'Python Basics' exists in the graph. No prerequisite relationships were returned within depth 3."
ARGS = {"query_type": "prerequisites", "name": "Python Basics"}


def result_without_prerequisites():
    """Exactly the shape the tool returns for a topic that exists and has no prerequisites."""
    return ok({"topic": PB, "max_depth": 3, "n_results": 0, "prerequisites": [], "topic_found": True, "topic_note": NOTE_EMPTY})


def result_with_prerequisites():
    return ok({"topic": {**PB, "name": "Machine Learning Concepts"}, "max_depth": 3, "n_results": 1, "topic_found": True,
               "topic_note": "The topic 'Machine Learning Concepts' exists in the graph; 1 prerequisite relationships returned within depth 3.",
               "prerequisites": [{"name": "Pandas DataFrames", "distance": 1, "direct": True, "path": ["Pandas DataFrames", "Machine Learning Concepts"]}]})


def agent_with(tmp_path, script, graph):
    llm = ScriptedLLM(script)
    return AdvisorAgent(llm=llm, tools=FakeTools(graph=graph).specs(), log_path=tmp_path / "log.jsonl"), llm


def tool_message(llm, decision=1):
    return next(m for m in llm.decision_inputs[decision] if isinstance(m, ToolMessage))


# ---------------------------------------------------------------- 1 and 6: topic exists WITH prerequisites; data.topic reaches the model
def test_topic_with_prerequisites_reaches_the_model_with_its_data_and_the_same_call_id(tmp_path):
    first = call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts"}))
    agent, llm = agent_with(tmp_path, [first, say("Learn Pandas DataFrames first.")], lambda a: result_with_prerequisites())
    r = agent.ask("What should I learn before Machine Learning Concepts?")
    tm = tool_message(llm)
    assert tm.tool_call_id == first.tool_calls[0]["id"] and tm.name == GRAPH_TOOL            # same call id, in order
    body = json.loads(tm.content)
    assert body["status"] == "ok" and body["data"]["topic"]["name"] == "Machine Learning Concepts"
    assert body["data"]["topic_found"] is True and "exists in the graph" in body["data"]["topic_note"]
    assert body["data"]["n_results"] == 1 and body["data"]["prerequisites"][0]["name"] == "Pandas DataFrames"
    assert 'Graph confirmed that the topic "Machine Learning Concepts" exists' in r.response
    assert "Pandas DataFrames (distance 1" in r.response


# ---------------------------------------------------------------- 2, 6, 7: topic exists WITHOUT prerequisites
def test_topic_without_prerequisites_is_confirmed_and_the_empty_list_is_explained(tmp_path):
    first = call((GRAPH_TOOL, ARGS))
    agent, llm = agent_with(tmp_path, [first, say('"Python Basics" has no prerequisites in the graph.')], lambda a: result_without_prerequisites())
    r = agent.ask('Find the topic "Python Basics" and its prerequisites.')
    body = json.loads(tool_message(llm).content)
    assert body["data"]["topic"]["name"] == "Python Basics" and body["data"]["n_results"] == 0      # data.topic survives compaction
    assert body["data"]["topic_found"] is True and body["data"]["topic_note"] == NOTE_EMPTY
    evidence = r.response.split("Evidence (from tools):")[1].split("Notes:")[0]
    assert 'Graph confirmed that the topic "Python Basics" exists (Python Programming, difficulty 1).' in evidence
    assert "No prerequisite relationships were returned within depth 3." in evidence
    assert "none found" not in r.response.lower() and "not found" not in r.response.lower()
    assert r.status == st.COMPLETED and r.iterations == 2


def test_the_execution_log_and_the_ui_trace_show_that_the_topic_was_found():
    res = result_without_prerequisites()
    out = summarize_output(GRAPH_TOOL, res)
    assert out["topic"] == "Python Basics" and out["topic_found"] is True and out["n_results"] == 0 and out["prerequisites"] == []
    assert ui.graph_relationships([{"tool": GRAPH_TOOL, "args": ARGS, "result": res}]) == [NOTE_EMPTY]
    assert ui.graph_relationships([{"tool": GRAPH_TOOL, "args": ARGS, "result": result_with_prerequisites()}]) == [
        "Pandas DataFrames -> Machine Learning Concepts   (prerequisite, distance 1)"]            # unchanged when there are relationships


# ---------------------------------------------------------------- 5: the model reads n_results = 0 as 'no such topic'
@pytest.mark.parametrize("wording", [
    'The topic "Python Basics" does not exist in the knowledge graph.',
    "I could not find Python Basics in the graph, so there are no prerequisites.",
    "There is no topic named Python Basics.",
])
def test_wording_that_denies_a_confirmed_topic_is_flagged(tmp_path, wording):
    agent, _ = agent_with(tmp_path, [call((GRAPH_TOOL, ARGS)), say(wording)], lambda a: result_without_prerequisites())
    r = agent.ask("prerequisites of Python Basics")
    assert 'says the topic "Python Basics" does not exist, but the graph confirmed that it exists' in r.response
    assert 'Graph confirmed that the topic "Python Basics" exists' in r.response                    # the true statement is in Evidence


@pytest.mark.parametrize("wording", [
    'The topic "Python Basics" does not have any prerequisites.',
    "Python Basics exists; no prerequisites were returned within depth 3.",
    "Machine Learning Concepts is not found in my notes, but that is another topic.",
])
def test_correct_wording_is_not_flagged(wording):
    st_ = {"tool_results": [{"iteration": 1, "tool": GRAPH_TOOL, "args": ARGS, "result": result_without_prerequisites()}], "messages": []}
    assert not [w for w in unsupported_claims(wording, st_) if "confirmed that it exists" in w]


# ---------------------------------------------------------------- 3: the topic really does not exist
def test_a_missing_topic_is_an_error_and_is_never_confirmed(tmp_path):
    missing = {"status": "error", "data": {"query": "Python Basicz", "suggestions": ["Python Basics"]},
               "error": "topic_not_found: no topic named 'Python Basicz' in the graph; did you mean: Python Basics?"}
    agent, _ = agent_with(tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Python Basicz"}))], lambda a: missing)
    r = agent.ask("prerequisites of Python Basicz")
    assert r.status == st.NEEDS_CLARIFICATION and "no topic called 'Python Basicz'" in r.response
    assert "confirmed that the topic" not in r.response
    assert evidence_lines(r.state["tool_results"]) == []                                         # a failure is never evidence


# ---------------------------------------------------------------- 4: the database is down: a failure, not "no such topic"
def test_a_connection_failure_is_reported_as_a_failure_not_as_a_missing_topic(tmp_path):
    down = error("neo4j_unavailable: cannot reach Neo4j at bolt://localhost:7687; is it running? (docker compose up -d)")
    agent, _ = agent_with(tmp_path, [call((GRAPH_TOOL, ARGS)), say("I could not query the graph right now.")], lambda a: down)
    r = agent.ask("prerequisites of Python Basics")
    assert r.status == st.COMPLETED                                                              # no 'which topic?' question
    assert "no topic called" not in r.response and "does not exist" not in r.response
    assert "Knowledge-graph query failed (neo4j_unavailable" in r.response
    assert "confirmed that the topic" not in r.response


def test_the_adapter_reports_an_unreachable_database_as_neo4j_unavailable_without_a_database():
    bad = graph_tool.Neo4jSettings("bolt://127.0.0.1:1", "neo4j", "irrelevant", "neo4j")         # nothing listens on port 1
    tools = build_tools(ToolConfig(neo4j_settings=bad))
    for args in (ARGS, {"query_type": "topics_covered", "name": "Python Basics"}):
        r = run_tool(tools, GRAPH_TOOL, args)
        assert r["status"] == "error" and r["error"].startswith("neo4j_unavailable"), r
        assert "topic" not in (r["data"] or {})                                                  # nothing is claimed about the topic


# ---------------------------------------------------------------- the live bug: a TOPIC name used with `topics_covered`
def patch_graph(monkeypatch):
    monkeypatch.setattr(graph_tool, "find_topics_covered", lambda *a, **k: error(
        "scope_not_found: no subject or course named 'Python Basics'; did you mean: Python Programming?",
        {"query": "Python Basics", "suggestions": ["Python Programming"]}))
    monkeypatch.setattr(graph_tool, "find_prerequisites", lambda *a, **k: result_without_prerequisites())


def test_a_topic_name_in_a_subject_query_is_explained_not_reported_as_missing(monkeypatch):
    patch_graph(monkeypatch)
    r = run_tool(build_tools(), GRAPH_TOOL, {"query_type": "topics_covered", "name": "Python Basics"})
    assert r["error"].startswith("wrong_query_type") and "is a topic (it exists in the graph)" in r["error"]
    assert r["data"]["valid_example"] == {"query_type": "prerequisites", "name": "Python Basics"}
    assert r["data"]["topic_found"] is True and r["data"]["topic"]["name"] == "Python Basics"
    assert error_kind(r) == "correct"                                                            # the model may retry at once


def test_the_agent_retries_with_the_right_query_type_and_never_says_the_topic_is_missing(tmp_path, monkeypatch):
    patch_graph(monkeypatch)
    llm = ScriptedLLM([call((GRAPH_TOOL, {"query_type": "topics_covered", "name": "Python Basics"})), say("Let me try another query type."),
                       call((GRAPH_TOOL, ARGS)), say("Python Basics exists and has no prerequisites.")])
    agent = AdvisorAgent(llm=llm, tools=build_tools(), log_path=tmp_path / "log.jsonl")
    r = agent.ask("Find the topic Python Basics and tell me everything the graph knows about it.")
    assert r.status == st.COMPLETED and r.state["retry_count"] == 1 and r.iterations == 4
    assert "no topic called" not in r.response and 'Graph confirmed that the topic "Python Basics" exists' in r.response
    assert [t["result"]["status"] for t in r.state["tool_results"]] == ["error", "ok"]


def test_a_missing_subject_is_not_called_a_missing_topic(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_tool, "find_topics_covered", lambda *a, **k: error(
        "scope_not_found: no subject or course named 'Astrology'; did you mean: Statistics?", {"query": "Astrology", "suggestions": ["Statistics"]}))
    monkeypatch.setattr(graph_tool, "find_prerequisites", lambda *a, **k: error("topic_not_found: no topic named 'Astrology' in the graph"))
    agent = AdvisorAgent(llm=ScriptedLLM([call((GRAPH_TOOL, {"query_type": "topics_covered", "name": "Astrology"}))]),
                         tools=build_tools(), log_path=tmp_path / "log.jsonl")
    r = agent.ask("What does Astrology cover?")
    assert r.status == st.NEEDS_CLARIFICATION and "no subject or course called 'Astrology'" in r.response
    assert "no topic called" not in r.response


# ---------------------------------------------------------------- 8: no regression for the other graph tools (compact view and prompt)
def test_other_graph_results_are_unchanged_by_the_compact_view():
    res = graph_ok()
    view = json.loads(compact_for_llm(GRAPH_TOOL, res))
    assert view["data"]["topic"]["name"] == "Machine Learning Concepts" and view["data"]["n_results"] == 2
    assert [p["name"] for p in view["data"]["prerequisites"]] == ["NumPy Arrays", "Pandas DataFrames"]
    assert all("description" not in p for p in view["data"]["prerequisites"])


def test_the_prompt_tells_the_model_how_to_read_an_empty_relationship_list():
    from src.agent.prompts import DECISION_PROMPT
    assert "means the topic EXISTS" in DECISION_PROMPT and "n_results counts relationships only" in DECISION_PROMPT


def test_the_confirmation_is_stated_once_per_topic_even_when_several_queries_ask_about_it():
    results = [{"iteration": 1, "tool": GRAPH_TOOL, "args": {"query_type": q, "name": "Python Basics"}, "result": result_without_prerequisites()}
               for q in ("prerequisites", "related", "resources")]
    lines = evidence_lines(results)
    assert sum('Graph confirmed that the topic "Python Basics" exists' in x for x in lines) == 1
    assert len(lines) == 4                                            # one confirmation + one relationship line per query
