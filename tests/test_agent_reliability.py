"""Reliability tuning for small local models (qwen2.5:3b): tool arguments, retries, clarification, multi-tool plans.

MOCKED tests: the LLM is a scripted fake that reproduces the mistakes a 3B model really made in the live runs
(see README, "Reliability tuning"). Everything else is the real code: argument schemas, validation, the
LangGraph workflow, the five-decision limit and the answer assembly. Live behavior is checked separately with
the real model (not part of pytest).
"""
import json
import re

import pytest
from langchain_core.messages import HumanMessage

from src.agent import AdvisorAgent, state as st
from src.agent.graph import AgentRuntime, is_agent_note
from src.agent.prompts import DECISION_PROMPT, RETRY_ASK_NOTE, RETRY_CORRECT_NOTE
from src.agent.state import serialize_state
from src.agent.tools import (ASK_TOOL, DATA_TOOLS, GRAPH_QUERY_TYPES, GRAPH_TOOL, ML_TOOL, RAG_TOOL, VALID_EXAMPLES,
                             build_tools, error_kind, run_tool)
from src.schemas import error, ok
from tests.agent_helpers import FakeTools, ScriptedLLM, ask, call, err_result, graph_ok, rag_ok, say

GOOD_GRAPH = {"query_type": "prerequisites", "name": "Machine Learning Concepts"}
BAD_GRAPH = {"node_types": ["prerequisites"], "name": "Machine Learning Concepts"}     # the real qwen2.5:3b mistake
ML_ARGS = {"code_module": "BBB", "code_presentation": "2014J"}
RAG_ARGS = {"query": "time management tips"}
Q_GRAPH = "What should I learn before Machine Learning Concepts?"


def make(tmp_path, script, fake=None, **kw):
    llm = ScriptedLLM(script)
    fake = fake or FakeTools()
    return AdvisorAgent(llm=llm, tools=fake.specs(), log_path=tmp_path / "log.jsonl", **kw), llm, fake


def notes(messages):
    """The retry nudges in a decision's input (the per-decision note is not one)."""
    return [m for m in messages if isinstance(m, HumanMessage) and is_agent_note(m)
            and m.content in (RETRY_CORRECT_NOTE, RETRY_ASK_NOTE)]


# ============================================================ 1. tool argument accuracy
def test_every_data_tool_and_ask_user_shows_required_args_and_a_valid_example():
    tools = build_tools()
    for name in (*DATA_TOOLS, ASK_TOOL):
        assert "REQUIRED" in tools[name].description and "Example:" in tools[name].description, name
    assert all(t in tools[GRAPH_TOOL].description for t in GRAPH_QUERY_TYPES)


def test_prompt_examples_are_valid_calls():
    """Every `call: tool {json}` line in the decision prompt must pass the real argument validation."""
    tools = build_tools()
    found = re.findall(r"call: (\w+) (\{.*\})", DECISION_PROMPT)
    assert {n for n, _ in found} == {ML_TOOL, RAG_TOOL, GRAPH_TOOL, ASK_TOOL}
    for name, raw in found:
        tools[name].args_schema.model_validate(json.loads(raw))        # raises on an invalid example
    assert all(tools[n].args_schema.model_validate(VALID_EXAMPLES[n]) for n in VALID_EXAMPLES)


@pytest.mark.parametrize("bad, field", [
    ({"name": "Machine Learning Concepts"}, "missing"),
    ({"query_type": "before", "name": "x"}, "invalid"),
    ({"query_type": "prerequisites", "name": "x", "topic": "y"}, "unknown"),
])
def test_validation_errors_are_structured(bad, field):
    fake = FakeTools()
    r = run_tool(fake.specs(), GRAPH_TOOL, bad)
    assert r["status"] == "error" and r["error"].startswith("invalid_arguments:")
    d = r["data"]
    assert d[field], d                                                  # the offending fields are listed
    assert d["valid_example"] == VALID_EXAMPLES[GRAPH_TOOL]
    assert error_kind(r) == "correct"
    assert fake.total == 0                                              # validated BEFORE any tool ran


def test_missing_query_type_hint_recovers_the_value_from_node_types():
    r = run_tool(FakeTools().specs(), GRAPH_TOOL, BAD_GRAPH)
    assert r["data"]["missing"] == ["query_type"] and r["data"]["unknown"] == []
    assert "Did you mean query_type='prerequisites'" in r["data"]["hint"]
    r2 = run_tool(FakeTools().specs(), GRAPH_TOOL, {"query_type": "nonsense", "name": "x"})
    assert all(t in r2["data"]["hint"] for t in GRAPH_QUERY_TYPES) and "Did you mean" not in r2["data"]["hint"]


def test_invalid_args_never_reach_any_tool_function():
    fake = FakeTools()
    specs = fake.specs()
    for name, bad in [(ML_TOOL, {"scenario": "weekly"}), (RAG_TOOL, {}), (RAG_TOOL, {"query": "x", "top_k": 99}),
                      (GRAPH_TOOL, {"query_type": "prerequisites", "limit": 0, "name": "x"})]:
        assert run_tool(specs, name, bad, "BBB 2014J")["error"].startswith("invalid_arguments:")
    assert fake.total == 0


def test_missing_name_for_a_graph_query_is_structured_too():
    r = run_tool(build_tools(), GRAPH_TOOL, {"query_type": "prerequisites"})   # reaches the adapter, not a schema error
    assert r["error"].startswith("invalid_arguments:") and r["data"]["missing"] == ["name"] and r["data"]["valid_example"]


def test_error_kinds():
    assert error_kind(ok({})) is None
    assert error_kind(error("invalid_arguments: x")) == "correct"
    assert error_kind(error("missing_fields: ['code_module']")) == "ask"
    assert error_kind(error("ungrounded_arguments: ['code_module']")) == "ask"
    for final in ("chroma_error: down", "topic_not_found: x", "invalid_values: module", "neo4j_unavailable: down",
                  "tool_exception: boom", "model_not_trained: x"):
        assert error_kind(error(final)) is None, final


def test_compact_view_of_an_error_keeps_the_correction_details():
    r = run_tool(FakeTools().specs(), GRAPH_TOOL, BAD_GRAPH)
    from src.agent.tools import compact_for_llm
    view = json.loads(compact_for_llm(GRAPH_TOOL, r))
    assert view["status"] == "error" and view["data"]["valid_example"] and "hint" in view["data"]
    rag = json.loads(compact_for_llm(RAG_TOOL, run_tool(FakeTools().specs(), RAG_TOOL, {})))
    assert "results" not in rag["data"]                                 # no empty fake result list on an error


# ============================================================ 2. retries
def test_a_failed_call_followed_by_prose_is_nudged_and_the_correction_counts(tmp_path):
    agent, llm, fake = make(tmp_path, [call((GRAPH_TOOL, BAD_GRAPH)), say("Let me try again with query_type."),
                                       call((GRAPH_TOOL, GOOD_GRAPH)), say("Learn NumPy and Pandas first.")])
    r = agent.ask(Q_GRAPH)
    assert r.status == st.COMPLETED and r.iterations == 4 == llm.n_decisions        # 4 decisions, all counted
    assert fake.calls[GRAPH_TOOL] == [{**GOOD_GRAPH, "max_depth": 3, "limit": 10, "include_same_subject": False}]
    assert r.state["retry_count"] == 1
    assert [t["status"] for t in r.tool_calls] == ["error", "ok"]
    seen = notes(llm.decision_inputs[2])                                # the model saw the nudge before its 3rd decision
    assert len(seen) == 1 and seen[0].content == RETRY_CORRECT_NOTE
    # the failed call is reported as a failure, never as evidence
    evidence = r.response.split("Evidence")[1].split("Notes")[0] if "Notes" in r.response else r.response.split("Evidence")[1]
    assert "NumPy Arrays" in evidence and "invalid_arguments" not in evidence
    assert "invalid_arguments" in r.response                            # ...but it is disclosed in the notes


def test_the_failed_result_is_what_the_model_sees_with_a_valid_example(tmp_path):
    agent, llm, _ = make(tmp_path, [call((GRAPH_TOOL, BAD_GRAPH)), say("retrying"), call((GRAPH_TOOL, GOOD_GRAPH)), say("done")])
    agent.ask(Q_GRAPH)
    tool_msg = [m for m in llm.decision_inputs[1] if getattr(m, "name", "") == GRAPH_TOOL][0]
    body = json.loads(tool_msg.content)
    assert body["status"] == "error" and body["data"]["valid_example"] == VALID_EXAMPLES[GRAPH_TOOL]
    assert "prerequisites" in body["data"]["hint"]


def test_retries_are_limited_and_the_five_decision_cap_still_holds(tmp_path):
    bad, prose = call((GRAPH_TOOL, BAD_GRAPH)), say("Let me try again.")
    agent, llm, fake = make(tmp_path, [bad, prose, bad, prose, bad], )
    llm.plain_script = [say("I could not complete the lookup.")]
    r = agent.ask(Q_GRAPH)
    assert r.iterations == 5 == llm.n_decisions and r.status == st.LIMIT_REACHED
    assert r.state["retry_count"] == 2 and fake.total == 0              # never executed an invalid call
    assert "could not" in r.response.lower() or "incomplete" in r.response.lower()


def test_always_failing_model_cannot_loop_forever(tmp_path):
    agent, llm, fake = make(tmp_path, [call((GRAPH_TOOL, BAD_GRAPH))] * 5)
    llm.plain_script = [say("The lookup failed every time.")]
    r = agent.ask(Q_GRAPH)
    assert r.iterations == 5 and llm.n_decisions == 5 and r.status == st.LIMIT_REACHED and fake.total == 0


def test_the_nudge_budget_is_two():
    rt = AgentRuntime(ScriptedLLM([]), build_tools(), 5, None)
    failed = [{"iteration": 1, "tool": GRAPH_TOOL, "args": {}, "result": error("invalid_arguments: x")}]
    base = {"tool_results": failed, "retry_count": 1, "messages": []}
    assert rt._retry_note(base, 2) is not None                          # second nudge allowed
    assert rt._retry_note({**base, "retry_count": 2}, 2) is None        # third is not
    last = {**base, "tool_results": [dict(failed[0], iteration=4)]}     # a fresh failure at decision 4 ...
    assert rt._retry_note(last, 5) is None                              # ... but decision 5 is the last: no room to retry
    assert rt._retry_note({**last, "tool_results": [dict(failed[0], iteration=3)]}, 4) is not None   # room at decision 4
    assert rt._retry_note({**base, "tool_results": [dict(failed[0], iteration=1)]}, 3) is None   # older failure: not "last call"


def test_a_retry_decision_is_only_routed_back_while_the_limit_allows():
    route = AgentRuntime.route_after_decide
    assert route({"selected_action": st.RETRY, "iteration": 3, "max_iterations": 5}) == "decide"
    assert route({"selected_action": st.RETRY, "iteration": 5, "max_iterations": 5}) == "finalize"


@pytest.mark.parametrize("failure", [err_result("chroma_error: down"), error("topic_not_found: no such topic"),
                                     error("neo4j_unavailable: down")])
def test_final_errors_are_reported_not_retried(tmp_path, failure):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("The search failed, so I cannot give sources.")],
                            fake=FakeTools(rag=failure))
    r = agent.ask("How can I manage my study time?")
    assert r.iterations == 2 and r.state["retry_count"] == 0 and not notes(llm.decision_inputs[1])
    assert r.status == st.COMPLETED and "chroma_error" in r.response or "topic_not_found" in r.response or "neo4j" in r.response


def test_success_followed_by_prose_is_never_nudged(tmp_path):
    agent, llm, _ = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("Plan your week.")])
    r = agent.ask("How can I manage my study time?")
    assert r.iterations == 2 and r.state["retry_count"] == 0 and llm.n_decisions == 2


def test_nudge_text_is_not_student_evidence(tmp_path):
    """A note that mentions BBB/2014J must not ground an invented module the student never wrote."""
    fake = FakeTools()
    rt = AgentRuntime(ScriptedLLM([]), fake.specs(), 5, None)
    state = {"iteration": 2, "messages": [HumanMessage(content="Predict my performance."),
                                          HumanMessage(content="note: use BBB 2014J", additional_kwargs={"agent_note": True})],
             "pending_tool_calls": [{"id": "c1", "name": ML_TOOL, "args": ML_ARGS}], "ignored_calls": []}
    out = rt.execute_tools(state)
    assert out["tool_results"][0]["result"]["error"].startswith("ungrounded_arguments") and fake.total == 0


# ============================================================ 3. clarification
def test_missing_student_info_is_asked_not_invented_and_the_reply_resumes_the_same_run(tmp_path):
    agent, llm, fake = make(tmp_path, [
        call((ML_TOOL, ML_ARGS)),                                       # the model invented BBB / 2014J
        say("I will need your module."),                                # then talked instead of asking
        ask("Which module and presentation are you in (for example BBB 2014J)?"),
        call((ML_TOOL, ML_ARGS)), say("Your estimate is about 73 out of 100.")])
    r1 = agent.ask("Predict my performance.")
    assert fake.total == 0                                              # invented values never reached the tool
    assert r1.status == st.NEEDS_CLARIFICATION and r1.iterations == 3
    assert r1.response == "Which module and presentation are you in (for example BBB 2014J)?"
    assert [n.content for n in notes(llm.decision_inputs[2])] == [RETRY_ASK_NOTE]
    run_id = agent.state["run_id"]
    r2 = agent.ask("I am in BBB, presentation 2014J")
    assert agent.state["run_id"] == run_id                              # same workflow, not a new request
    assert r2.status == st.COMPLETED and r2.iterations == 5 and llm.n_decisions == 5   # counter carried over, cap kept
    assert fake.calls[ML_TOOL] == [ML_ARGS] and "73" in r2.response


def test_prose_question_for_a_prediction_becomes_a_clarification(tmp_path):
    agent, llm, fake = make(tmp_path, [say("Which module and presentation are you in?"),
                                       call((ML_TOOL, ML_ARGS)), say("About 73 out of 100.")])
    r1 = agent.ask("Can you predict my performance?")
    assert r1.status == st.NEEDS_CLARIFICATION and r1.iterations == 1 and fake.total == 0
    assert r1.response == "Which module and presentation are you in?"
    assert [e["action"] for e in r1.log] == ["decide", "ask_user"] and r1.log[0]["summary"].startswith("ask the student")
    run_id = agent.state["run_id"]
    r2 = agent.ask("BBB 2014J")
    assert agent.state["run_id"] == run_id and r2.status == st.COMPLETED and r2.iterations == 3
    assert fake.calls[ML_TOOL] == [ML_ARGS]


def test_prose_request_for_information_without_a_question_mark_is_also_a_clarification(tmp_path):
    """Seen live: the model wrote 'Please provide the module code ... like this: BBB 2014J.' (ends with a period)."""
    agent, _, fake = make(tmp_path, [say("To predict your performance, I need your module and presentation. "
                                         "Please provide them like this: BBB 2014J.")])
    r = agent.ask("Can you predict my performance?")
    assert r.status == st.NEEDS_CLARIFICATION and r.iterations == 1 and fake.total == 0 and "Please provide" in r.response


@pytest.mark.parametrize("question, reply", [
    ("How are predictions of my performance made?", "They come from a regression model trained on past students."),
    ("I am in BBB 2014J, can you predict my performance?", "Which scores do you have so far?"),   # presentation named
])
def test_prose_is_not_a_clarification_for_explanations_or_when_the_presentation_is_known(tmp_path, question, reply):
    agent, _, _ = make(tmp_path, [say(reply)])
    assert agent.ask(question).status == st.COMPLETED


@pytest.mark.parametrize("question, reply", [
    ("Hi there!", "Hello! How can I help you today?"),
    ("How should I study for exams?", "Would you like tips on planning or on memory techniques?"),
])
def test_other_prose_ending_in_a_question_is_a_normal_answer(tmp_path, question, reply):
    agent, _, _ = make(tmp_path, [say(reply)])
    r = agent.ask(question)
    assert r.status == st.COMPLETED and r.iterations == 1 and r.response.startswith(reply)


def test_prose_question_after_tool_results_is_not_a_clarification(tmp_path):
    agent, _, _ = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("Done. Want more detail?")])
    assert agent.ask("Predict my study time needs").status == st.COMPLETED


def test_reply_to_a_clarification_cannot_exceed_five_decisions(tmp_path):
    agent, llm, fake = make(tmp_path, [ask("Which module?")] * 3 + [call((RAG_TOOL, RAG_ARGS))] * 5)
    llm.plain_script = [say("limit")]
    agent.ask("Predict my grade")
    for reply in ("one", "two"):
        assert agent.ask(reply).status == st.NEEDS_CLARIFICATION
    r = agent.ask("three")                                              # the 4th and 5th decisions, then forced final
    assert r.iterations == 5 and llm.n_decisions == 5 and r.status == st.LIMIT_REACHED


# ============================================================ 4. multi-tool planning
def test_prompt_teaches_multi_tool_planning_without_forcing_it():
    assert "BOTH tools in the same decision" in DECISION_PROMPT and "fewest tools" in DECISION_PROMPT
    assert "call only that one" in DECISION_PROMPT


def test_graph_plus_rag_in_one_decision(tmp_path):
    agent, llm, fake = make(tmp_path, [call((GRAPH_TOOL, GOOD_GRAPH), (RAG_TOOL, RAG_ARGS)), say("Learn NumPy, plan weekly.")])
    r = agent.ask("What should I learn before Machine Learning Concepts, and how should I plan my study time?")
    assert r.iterations == 2 and (fake.count(GRAPH_TOOL), fake.count(RAG_TOOL), fake.count(ML_TOOL)) == (1, 1, 0)
    assert "NumPy Arrays" in r.response and "time_management_and_planning.md" in r.response


def test_ml_plus_rag_in_one_decision(tmp_path):
    agent, llm, fake = make(tmp_path, [call((ML_TOOL, ML_ARGS), (RAG_TOOL, RAG_ARGS)), say("About 73; plan weekly.")])
    r = agent.ask("I am in BBB 2014J. Predict my performance and give me study tips.")
    assert r.iterations == 2 and (fake.count(ML_TOOL), fake.count(RAG_TOOL), fake.count(GRAPH_TOOL)) == (1, 1, 0)
    assert "estimate" in r.response.lower() and "time_management_and_planning.md" in r.response


def test_one_tool_is_enough_for_a_one_part_question(tmp_path):
    agent, _, fake = make(tmp_path, [call((GRAPH_TOOL, GOOD_GRAPH)), say("NumPy first.")])
    agent.ask(Q_GRAPH)
    assert (fake.count(GRAPH_TOOL), fake.count(RAG_TOOL), fake.count(ML_TOOL)) == (1, 0, 0)


def test_two_step_plan_across_decisions_still_works(tmp_path):
    agent, llm, fake = make(tmp_path, [call((GRAPH_TOOL, GOOD_GRAPH)), call((RAG_TOOL, RAG_ARGS)), say("Both done.")])
    r = agent.ask("Prerequisites for Machine Learning Concepts and study tips?")
    assert r.iterations == 3 and fake.total == 2


# ============================================================ state
def test_retry_count_is_part_of_the_serializable_state(tmp_path):
    agent, _, _ = make(tmp_path, [call((GRAPH_TOOL, BAD_GRAPH)), say("again"), call((GRAPH_TOOL, GOOD_GRAPH)), say("ok")])
    r = agent.ask(Q_GRAPH)
    dumped = json.loads(json.dumps(serialize_state(r.state), default=str))
    assert dumped["retry_count"] == 1
    assert st.initial_state("r", "q", [])["retry_count"] == 0
    assert any(m["type"] == "human" and m["content"] == RETRY_CORRECT_NOTE for m in dumped["messages"])


def test_agent_notes_do_not_leak_into_the_next_question_history(tmp_path):
    agent, llm, _ = make(tmp_path, [call((GRAPH_TOOL, BAD_GRAPH)), say("again"), call((GRAPH_TOOL, GOOD_GRAPH)), say("ok"),
                                    say("Hello again.")])
    agent.ask(Q_GRAPH)
    agent.ask("thanks")
    assert not notes(llm.decision_inputs[-1])


# ============================================================ subject vs topic (SIMULATED graph tool, no database needed)
def test_a_subject_name_gets_a_wrong_query_type_error_instead_of_a_bare_not_found(monkeypatch):
    from src.tools import graph_tool
    monkeypatch.setattr(graph_tool, "find_prerequisites", lambda *a, **k: error("topic_not_found: no topic named 'x'"))
    monkeypatch.setattr(graph_tool, "find_topics_covered",
                        lambda *a, **k: ok({"scope": {"type": "subject", "id": "python-programming", "name": "Python Programming"}}))
    r = run_tool(build_tools(), GRAPH_TOOL, {"query_type": "prerequisites", "name": "Python programming"})
    assert r["error"].startswith("wrong_query_type") and "topics_covered" in r["error"]
    assert r["data"]["valid_example"] == {"query_type": "topics_covered", "name": "Python Programming"}
    assert error_kind(r) == "correct"


def test_a_genuinely_unknown_topic_stays_a_plain_not_found(monkeypatch):
    from src.tools import graph_tool
    monkeypatch.setattr(graph_tool, "find_prerequisites", lambda *a, **k: error("topic_not_found: no topic named 'x'"))
    monkeypatch.setattr(graph_tool, "find_topics_covered", lambda *a, **k: error("scope_not_found: no subject named 'x'"))
    r = run_tool(build_tools(), GRAPH_TOOL, {"query_type": "prerequisites", "name": "Nonsense"})
    assert r["error"].startswith("topic_not_found") and error_kind(r) is None


# ============================================================ prerequisite relationships for a subject (SIMULATED graph tool)
def test_topics_covered_carries_the_direct_prerequisite_edges_between_its_topics(monkeypatch):
    from src.agent.final import evidence_lines
    from src.tools import graph_tool
    topics = [{"id": "a", "name": "Python Basics", "difficulty": 1}, {"id": "b", "name": "Control Flow", "difficulty": 1},
              {"id": "c", "name": "Functions", "difficulty": 2}]
    monkeypatch.setattr(graph_tool, "find_topics_covered", lambda *a, **k: ok(
        {"scope": {"type": "Subject", "name": "Python Programming"}, "n_results": 3, "topics": topics}))
    calls = []
    def fake_edges(ids, **k):
        calls.append(list(ids))
        return ok({"n_topics": 3, "edges": [{"topic": "Control Flow", "requires": ["Python Basics"]},
                                            {"topic": "Functions", "requires": ["Control Flow", "Python Basics"]}]})
    monkeypatch.setattr(graph_tool, "find_direct_prerequisites", fake_edges)
    r = run_tool(build_tools(), GRAPH_TOOL, {"query_type": "topics_covered", "name": "Python Programming"})
    assert r["status"] == "ok" and r["data"]["prerequisite_edges_complete"] is True
    assert r["data"]["prerequisite_edges"] == [{"topic": "Control Flow", "requires": ["Python Basics"]},
                                               {"topic": "Functions", "requires": ["Control Flow", "Python Basics"]}]
    assert calls == [["a", "b", "c"]]                                  # ONE call for all topics (no N+1)
    line = evidence_lines([{"iteration": 1, "tool": GRAPH_TOOL, "args": {"query_type": "topics_covered", "name": "Python Programming"},
                            "result": r}])[0]
    assert "Direct prerequisites among them: Control Flow requires Python Basics; Functions requires Control Flow, Python Basics" in line


def test_a_failing_edge_query_marks_the_edges_incomplete_instead_of_hiding_it(monkeypatch):
    from src.tools import graph_tool
    monkeypatch.setattr(graph_tool, "find_topics_covered", lambda *a, **k: ok(
        {"scope": {"type": "Subject", "name": "S"}, "n_results": 1, "topics": [{"id": "a", "name": "A", "difficulty": 1}]}))
    monkeypatch.setattr(graph_tool, "find_direct_prerequisites", lambda *a, **k: error("neo4j_unavailable: down"))
    r = run_tool(build_tools(), GRAPH_TOOL, {"query_type": "topics_covered", "name": "S"})
    assert r["status"] == "ok" and r["data"]["prerequisite_edges"] == [] and r["data"]["prerequisite_edges_complete"] is False


def test_more_topics_than_the_edge_limit_are_reported_as_incomplete(monkeypatch):
    from src.agent.tools import MAX_EDGE_TOPICS
    from src.tools import graph_tool
    many = [{"id": f"t{i}", "name": f"T{i}", "difficulty": 1} for i in range(MAX_EDGE_TOPICS + 3)]
    monkeypatch.setattr(graph_tool, "find_topics_covered", lambda *a, **k: ok(
        {"scope": {"type": "Subject", "name": "Big"}, "n_results": len(many), "topics": many}))
    seen = []
    monkeypatch.setattr(graph_tool, "find_direct_prerequisites", lambda ids, **k: (seen.append(len(ids)), ok({"edges": []}))[1])
    r = run_tool(build_tools(), GRAPH_TOOL, {"query_type": "topics_covered", "name": "Big"})
    assert seen == [MAX_EDGE_TOPICS] and r["data"]["prerequisite_edges_complete"] is False


# ============================================================ unknown topic with similar names -> ask the student (SIMULATED graph)
def not_found(query="Mathematics", suggestions=("Matrices", "Python Basics")):
    msg = f"topic_not_found: no topic named '{query}' in the graph; did you mean: {', '.join(suggestions)}?"
    return {"status": "error", "data": {"query": query, "suggestions": list(suggestions)}, "error": msg}


def test_an_unknown_topic_with_similar_names_is_put_to_the_student_not_guessed(tmp_path):
    fake = FakeTools(graph=lambda a: not_found())
    agent, llm, _ = make(tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Mathematics"}))], fake)
    r = agent.ask("What should I learn before Mathematics?")
    assert r.status == st.NEEDS_CLARIFICATION and r.iterations == 1 and llm.n_decisions == 1      # no second model call
    assert "'Mathematics'" in r.response and "Matrices" in r.response and "Python Basics" in r.response
    assert "similar spellings and may not be what you mean" in r.response
    assert "prerequisite" not in r.response.lower()                    # the suggestions are not presented as prerequisites
    assert [e["action"] for e in r.log] == ["decide", "tool_call", "ask_user"]
    assert r.state["tool_results"][0]["result"]["status"] == "error"   # the failure stays a failure, never evidence


def test_the_reply_to_an_unknown_topic_question_resumes_the_same_run(tmp_path):
    calls = iter([not_found(), graph_ok()])
    fake = FakeTools(graph=lambda a: next(calls))
    agent, llm, _ = make(tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Mathematics"})),
                                    call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts"})),
                                    say("Learn NumPy and Pandas first.")], fake)
    r1 = agent.ask("What should I learn before Mathematics?")
    run_id = r1.state["run_id"]
    r2 = agent.ask("I mean Machine Learning Concepts")
    assert r2.status == st.COMPLETED and r2.state["run_id"] == run_id and r2.iterations == 3     # counter carried over
    assert "NumPy Arrays" in r2.response and fake.count(GRAPH_TOOL) == 2


def test_no_question_is_asked_without_similar_names(tmp_path):
    fake = FakeTools(graph=lambda a: {"status": "error", "data": None, "error": "topic_not_found: no topic named 'x'"})
    agent, _, _ = make(tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "x"})), say("The graph has no such topic.")], fake)
    r = agent.ask("prerequisites of x")
    assert r.status == st.COMPLETED and r.iterations == 2


def test_no_question_when_another_tool_succeeded_in_the_same_decision(tmp_path):
    fake = FakeTools(graph=lambda a: not_found())
    agent, _, _ = make(tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Mathematics"}), (RAG_TOOL, RAG_ARGS)),
                                  say("Only the documents answered.")], fake)
    r = agent.ask("Mathematics prerequisites and study tips")
    assert r.status == st.COMPLETED and r.iterations == 2 and "Document:" in r.response


def test_at_the_decision_limit_the_forced_answer_is_used_instead_of_a_question(tmp_path):
    fake = FakeTools(graph=lambda a: not_found())
    script = [call((RAG_TOOL, RAG_ARGS))] * 4 + [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Mathematics"}))]
    agent, llm, _ = make(tmp_path, script, fake)
    llm.plain_script = [say("Could not finish.")]
    r = agent.ask("x")
    assert r.status == st.LIMIT_REACHED and r.iterations == 5


def test_several_unknown_topics_in_one_decision_give_one_question_naming_all(tmp_path):
    fake = FakeTools(graph=lambda a: not_found(a["name"], ("Matrices",)))
    agent, _, _ = make(tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Mathematics"}),
                                       (GRAPH_TOOL, {"query_type": "dependents", "name": "Algebra II"}))], fake)
    r = agent.ask("Mathematics and Algebra II")
    assert r.status == st.NEEDS_CLARIFICATION and "'Mathematics', 'Algebra II'" in r.response and r.response.count("Matrices") == 1
