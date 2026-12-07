"""LangGraph agent: decisions, routing, iteration cap, clarification, grounding, logging.

The LLM is a scripted fake (no API key, no network). Tools are canned doubles that still use the
real argument schemas, so validation, routing and result handling are the real code paths.
"""
import json
import re
from datetime import datetime

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from src import config
from src.agent import AdvisorAgent, AgentConfigError, state as st
from src.agent.graph import MAX_CALLS_PER_DECISION, AgentRuntime
from src.agent.llm import build_default_llm
from src.agent.state import serialize_state
from src.agent.tools import ASK_TOOL, GRAPH_TOOL, ML_TOOL, RAG_TOOL
from tests.agent_helpers import (FakeTools, ScriptedLLM, ask, call, err_result, failing, graph_ok, ml_ok, rag_ok, say,
                                 without_notes)

RAG_ARGS = {"query": "time management tips"}
GRAPH_ARGS = {"query_type": "prerequisites", "name": "Machine Learning Concepts"}
ML_ARGS = {"code_module": "BBB", "code_presentation": "2014J"}


def make(tmp_path, script, fake=None, **kw):
    llm = ScriptedLLM(script)
    fake = fake or FakeTools()
    agent = AdvisorAgent(llm=llm, tools=fake.specs(), log_path=tmp_path / "agent_runs.jsonl", **kw)
    return agent, llm, fake


def tool_msgs(messages):
    return [m for m in messages if isinstance(m, ToolMessage)]


# ============================================================ single-tool requests
def test_ml_only_request_uses_only_the_ml_tool(tmp_path):
    agent, llm, fake = make(tmp_path, [call((ML_TOOL, ML_ARGS)), say("Your estimated score is about 73.")])
    r = agent.ask("I am in module BBB, presentation 2014J. Predict my performance before it starts.")
    assert r.status == st.COMPLETED and r.iterations == 2 and llm.n_decisions == 2
    assert (fake.count(ML_TOOL), fake.count(RAG_TOOL), fake.count(GRAPH_TOOL)) == (1, 0, 0)
    assert fake.calls[ML_TOOL][0] == ML_ARGS                       # no values added by the adapter
    assert "73" in r.response and "Prediction (early scenario" in r.response
    assert "not a final course grade" in r.response and "withdrawal" in r.response   # mandatory ML caveat
    assert "Low-confidence" in r.response


def test_rag_only_request_uses_only_the_knowledge_base(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("Block study time in a calendar.")])
    r = agent.ask("How can I manage my study time better?")
    assert (fake.count(ML_TOOL), fake.count(RAG_TOOL), fake.count(GRAPH_TOOL)) == (0, 1, 0)
    assert "time_management_and_planning.md" in r.response and "passage d1:0000" in r.response
    assert "similarity 0.61" in r.response
    assert "sample demonstration content" in r.response              # sample-document limitation


def test_graph_only_request_uses_only_the_graph(tmp_path):
    agent, llm, fake = make(tmp_path, [call((GRAPH_TOOL, GRAPH_ARGS)), say("Learn pandas first.")])
    r = agent.ask("What should I learn before Machine Learning Concepts?")
    assert (fake.count(ML_TOOL), fake.count(RAG_TOOL), fake.count(GRAPH_TOOL)) == (0, 0, 1)
    assert "NumPy Arrays -> Pandas DataFrames -> Machine Learning Concepts" in r.response   # relationship context kept
    assert "distance 2" in r.response and "knowledge graph is sample demonstration content" in r.response


def test_multi_tool_request_runs_both_tools_in_one_decision(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS), (GRAPH_TOOL, GRAPH_ARGS)), say("Combined advice.")])
    r = agent.ask("How should I study for machine learning and what do I need to know first?")
    assert llm.n_decisions == 2 and r.iterations == 2                 # ONE decision selected two tools
    assert fake.count(RAG_TOOL) == fake.count(GRAPH_TOOL) == 1 and fake.count(ML_TOOL) == 0
    assert {t["iteration"] for t in r.tool_calls} == {1}
    assert "Document:" in r.response and "Graph, prerequisites" in r.response


def test_sequential_tools_across_decisions(tmp_path):
    agent, llm, fake = make(tmp_path, [call((GRAPH_TOOL, GRAPH_ARGS)), call((RAG_TOOL, RAG_ARGS)), say("Done.")])
    r = agent.ask("Prerequisites and study tips for machine learning?")
    assert [t["iteration"] for t in r.tool_calls] == [1, 2] and r.iterations == 3


# ============================================================ no unnecessary tool calls / early termination
def test_greeting_needs_no_tools(tmp_path):
    agent, llm, fake = make(tmp_path, [say("Hello! Ask me about study strategies, prerequisites or predictions.")])
    r = agent.ask("Hi there")
    assert fake.total == 0 and r.tool_calls == [] and r.iterations == 1 and r.status == st.COMPLETED
    assert "Evidence" not in r.response and "Notes" not in r.response       # nothing to ground, nothing appended


def test_early_termination_stops_after_first_decision(tmp_path):
    agent, llm, fake = make(tmp_path, [say("Answer.")])
    r = agent.ask("What does TMA stand for?")
    assert llm.n_decisions == 1 and r.iterations == 1 and llm.n_plain == 0


def test_general_question_does_not_ask_for_prediction_inputs(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("Try spaced repetition.")])
    r = agent.ask("What study techniques work well?")
    assert r.status == st.COMPLETED and not agent.awaiting_clarification and fake.count(ML_TOOL) == 0


def test_all_tools_are_offered_but_not_all_are_called(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("ok")])
    agent.ask("study tips?")
    assert llm.bound_tool_names == [ML_TOOL, RAG_TOOL, GRAPH_TOOL, ASK_TOOL]
    assert fake.total == 1


# ============================================================ clarification
def test_missing_information_triggers_a_clarification_and_then_resumes(tmp_path):
    agent, llm, fake = make(tmp_path, [
        ask("Which module and presentation are you in (for example BBB, 2014J)?"),
        call((ML_TOOL, ML_ARGS)),
        say("Estimated.")])
    r1 = agent.ask("Can you predict my performance?")
    assert r1.status == st.NEEDS_CLARIFICATION and "module and presentation" in r1.response
    assert fake.total == 0 and r1.iterations == 1 and agent.awaiting_clarification
    assert r1.state["final_response"] is None and r1.state["clarification"]
    r2 = agent.ask("BBB, 2014J")
    assert r2.status == st.COMPLETED and r2.iterations == 3          # counter carried over, not reset
    assert fake.calls[ML_TOOL][0] == ML_ARGS
    msgs = without_notes(llm.decision_inputs[1])
    kinds = [type(m).__name__ for m in msgs]
    assert kinds[-2:] == ["ToolMessage", "HumanMessage"]               # ask_user answered with a tool result, then the reply
    assert msgs[-1].content == "BBB, 2014J" and msgs[1].content == "Can you predict my performance?"
    assert not agent.awaiting_clarification


def test_clarification_cannot_loop_forever(tmp_path):
    agent, llm, fake = make(tmp_path, [ask(f"question {i}?") for i in range(1, 6)] + [say("Summary of what is known.")])
    for i in range(1, 6):
        r = agent.ask("I don't know" if i > 1 else "predict me")
        assert r.status == st.NEEDS_CLARIFICATION and r.iterations == i
    r = agent.ask("still don't know")
    assert r.status == st.LIMIT_REACHED and llm.n_decisions == 5       # no 6th decision, however many replies
    assert "limit of 5 agent decisions" in r.response and "question 5?" in r.response   # unresolved question reported


def test_only_one_question_is_asked_at_a_time(tmp_path):
    two = call((ASK_TOOL, {"question": "first?"}), (ASK_TOOL, {"question": "second?"}))
    agent, llm, fake = make(tmp_path, [two, say("ok")])
    r = agent.ask("predict")
    assert r.response == "first?"
    agent.ask("answer")
    assert len(tool_msgs(llm.decision_inputs[1])) == 2                 # both ask calls answered, so history stays valid


def test_ask_together_with_tools_runs_the_tools_first(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS), (ASK_TOOL, {"question": "module?"})), say("done")])
    r = agent.ask("study tips and a prediction")
    assert fake.count(RAG_TOOL) == 1 and r.status == st.COMPLETED
    skipped = [m for m in tool_msgs(llm.decision_inputs[1]) if "skipped" in m.content]
    assert len(skipped) == 1


# ============================================================ tool failures
def test_failed_tool_is_reported_not_treated_as_empty_success(tmp_path):
    fake = FakeTools(rag=err_result("chroma_error: database offline"))
    agent, llm, _ = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("I could not look that up.")], fake)
    r = agent.ask("study tips?")
    assert r.status == st.COMPLETED and r.tool_calls == [{"iteration": 1, "tool": RAG_TOOL, "status": "error"}]
    assert "Document search failed (chroma_error: database offline)" in r.response
    assert "Document:" not in r.response and "sample demonstration content" not in r.response   # nothing from it was used
    fed_back = json.loads(tool_msgs(llm.decision_inputs[1])[0].content)
    assert fed_back["status"] == "error" and "database offline" in fed_back["error"]


def test_a_crashing_tool_does_not_crash_the_agent(tmp_path):
    fake = FakeTools(graph=failing("neo4j exploded"))
    agent, llm, _ = make(tmp_path, [call((GRAPH_TOOL, GRAPH_ARGS)), say("Sorry, the graph failed.")], fake)
    r = agent.ask("prerequisites?")
    assert r.status == st.COMPLETED
    res = r.state["tool_results"][0]["result"]
    assert res["status"] == "error" and res["error"].startswith("tool_exception: RuntimeError: neo4j exploded")


def test_unknown_tool_and_invalid_arguments_are_structured_errors(tmp_path):
    agent, llm, fake = make(tmp_path, [call(("drop_database", {"x": 1}), (RAG_TOOL, {"query": "q", "top_k": 99}),
                                           (GRAPH_TOOL, {"query_type": "cypher", "name": "MATCH (n) DELETE n"})),
                                      say("let me try"),               # prose after failed calls: nudged once to fix them
                                      say("could not run those")])     # the model gives up: this is the final answer
    r = agent.ask("do something odd")
    assert r.status == st.COMPLETED and r.iterations == 3 and "could not run those" in r.response
    errors = [t["result"]["error"] for t in r.state["tool_results"]]
    assert errors[0].startswith("unknown_tool") and errors[1].startswith("invalid_arguments")
    assert errors[2].startswith("invalid_arguments")                    # raw Cypher is not a valid query_type
    assert fake.total == 0


def test_agent_recovers_from_a_tool_error_in_a_later_decision(tmp_path):
    fake = FakeTools(rag=err_result("embedding_error: model missing"))
    agent, llm, _ = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), call((GRAPH_TOOL, GRAPH_ARGS)), say("Used the graph.")], fake)
    r = agent.ask("how to learn ML?")
    assert [t["status"] for t in r.tool_calls] == ["error", "ok"] and r.status == st.COMPLETED
    assert "Document search failed" in r.response and "Graph, prerequisites" in r.response


def test_recovered_failures_are_labelled_as_such_in_the_notes(tmp_path):
    seq = iter([err_result("graph_error: transient failure"), graph_ok()])
    fake = FakeTools(graph=lambda a: next(seq))
    agent, llm, _ = make(tmp_path, [call((GRAPH_TOOL, GRAPH_ARGS)), call((GRAPH_TOOL, GRAPH_ARGS)), say("fixed")], fake)
    r = agent.ask("prereqs of x")
    assert "Knowledge-graph query failed (graph_error" in r.response
    assert "a later call to the same tool succeeded" in r.response and "no result from it was used" not in r.response


def test_graph_not_found_error_keeps_suggestions_for_the_model(tmp_path):
    fake = FakeTools(graph=lambda a: {"status": "error", "data": {"query": "x", "suggestions": ["Perceptron"]},
                                      "error": "topic_not_found: no topic named 'x'; did you mean: Perceptron?"})
    agent, llm, _ = make(tmp_path, [call((GRAPH_TOOL, GRAPH_ARGS))], fake)
    r = agent.ask("prerequisites of x")
    fed = json.loads(tool_msgs(r.state["messages"])[0].content)             # the structured error with the suggestions
    assert fed["data"]["suggestions"] == ["Perceptron"]
    assert r.status == st.NEEDS_CLARIFICATION and "Perceptron" in r.response and r.iterations == 1   # the student is asked


# ============================================================ structured feedback and grounding
def test_tool_results_are_fed_back_in_structured_form(tmp_path):
    fake = FakeTools()
    agent, llm, _ = make(tmp_path, [call((RAG_TOOL, RAG_ARGS), (GRAPH_TOOL, GRAPH_ARGS), (ML_TOOL, ML_ARGS)), say("ok")], fake)
    agent.ask("BBB 2014J: study tips, prerequisites and a prediction")
    fed = {m.name: json.loads(m.content) for m in tool_msgs(llm.decision_inputs[1])}
    rag = fed[RAG_TOOL]["data"]["results"][0]
    assert {"source", "page", "title", "chunk_id", "similarity", "text"} <= set(rag) and rag["source"].endswith(".md")
    pre = fed[GRAPH_TOOL]["data"]["prerequisites"][0]
    assert pre["path"] == ["NumPy Arrays", "Pandas DataFrames", "Machine Learning Concepts"] and pre["distance"] == 2
    assert "description" not in pre                                      # bulky field dropped for the model
    ml = fed[ML_TOOL]["data"]
    assert ml["scenario"] == "early" and "PREDICTION" in ml["label"] and "withdrawal" in ml["scope_caveat"]
    assert all(set(v) >= {"tool", "status", "error", "data"} for v in fed.values())


def test_full_envelopes_are_preserved_in_state(tmp_path):
    agent, llm, fake = make(tmp_path, [call((GRAPH_TOOL, GRAPH_ARGS)), say("ok")])
    r = agent.ask("prereqs")
    rec = r.state["tool_results"][0]
    assert set(rec["result"]) == {"status", "data", "error"} and rec["result"] == graph_ok()
    assert rec["tool"] == GRAPH_TOOL and rec["iteration"] == 1 and rec["args"]["name"] == "Machine Learning Concepts"


def test_evidence_section_contains_only_real_tool_sources(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("According to invented_book.pdf you should study.")])
    r = agent.ask("study tips")
    body, _, rest = r.response.partition("Evidence (from tools):")
    assert "invented_book.pdf" in body and "invented_book.pdf" not in rest        # model text is not evidence
    assert "time_management_and_planning.md" in rest and "staying_on_track_online_courses.txt" in rest


def test_prediction_caveats_are_added_even_if_the_model_forgets_them(tmp_path):
    agent, llm, fake = make(tmp_path, [call((ML_TOOL, ML_ARGS)), say("You will score 73.03 in your final grade!")])
    r = agent.ask("BBB 2014J predict")
    assert "not a final course grade" in r.response and "does not predict withdrawal or dropout" in r.response
    assert "estimate, not an actual result" in r.response


def test_no_prediction_evidence_when_the_prediction_failed(tmp_path):
    fake = FakeTools(ml=err_result("model_not_trained: run scripts/train_oulad_model.py"))
    agent, llm, _ = make(tmp_path, [call((ML_TOOL, ML_ARGS)), say("No prediction is available.")], fake)
    r = agent.ask("BBB 2014J predict")
    assert "Prediction (" not in r.response and "Prediction failed (model_not_trained" in r.response
    assert "not a final course grade" not in r.response               # no prediction was made, so no prediction caveat


# ============================================================ inventing values is blocked
def test_invented_prediction_inputs_are_blocked_before_the_tool_runs(tmp_path):
    agent, llm, fake = make(tmp_path, [
        call((ML_TOOL, {"code_module": "ZZZ", "code_presentation": "2099J", "n_submitted": 3, "score_mean": 85})),
        ask("Which module are you in?")])
    r = agent.ask("predict my performance")                       # no module, no numbers in the student's words
    assert fake.count(ML_TOOL) == 0
    err = r.state["tool_results"][0]["result"]["error"]
    assert err.startswith("ungrounded_arguments") and "code_module" in err and "n_submitted" in err
    assert r.status == st.NEEDS_CLARIFICATION


def test_values_the_student_gave_are_allowed_including_computed_means(tmp_path):
    args = {**ML_ARGS, "n_submitted": 2, "score_mean": 70}         # 70 = mean of 80 and 60, which the student stated
    agent, llm, fake = make(tmp_path, [call((ML_TOOL, args)), say("ok")])
    agent.ask("Module BBB 2014J. I submitted 2 assignments and scored 80 and 60.")
    assert fake.count(ML_TOOL) == 1 and fake.calls[ML_TOOL][0]["score_mean"] == 70


# ============================================================ iteration limit
def test_exactly_five_decisions_then_a_forced_grounded_answer(tmp_path):
    llm = ScriptedLLM([call((RAG_TOOL, {"query": f"q{i}"})) for i in range(1, 8)], plain=[say("Best effort summary.")])
    fake = FakeTools()
    agent = AdvisorAgent(llm=llm, tools=fake.specs(), log_path=tmp_path / "agent_runs.jsonl")
    r = agent.ask("endless questions")                                 # the model would keep asking for tools forever
    assert r.status == st.LIMIT_REACHED and r.iterations == 5
    assert llm.n_decisions == 5 and fake.count(RAG_TOOL) == 5
    assert llm.n_plain == 1                                            # one forced final-composition call, no tools bound
    assert len(llm.script) == 2                                        # decisions 6 and 7 were never taken
    assert "limit of 5 agent decisions was reached" in r.response and "Best effort summary." in r.response
    assert "time_management_and_planning.md" in r.response            # still grounded in the five results
    assert max(e["iteration"] for e in r.log) == 5


def test_final_composition_receives_the_results_and_the_limit_reason(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, {"query": f"q{i}"})) for i in range(5)] + [say("summary")])
    agent.ask("x")
    system, human = llm.plain_inputs[0]
    assert isinstance(system, SystemMessage) and "limit of 5 agent decisions" in system.content
    assert "time_management_and_planning.md" in human.content and "Tool results" in human.content
    assert not any(isinstance(m, ToolMessage) for m in llm.plain_inputs[0])     # plain transcript, no tool protocol


def test_sixth_decision_is_blocked_at_node_level(tmp_path):
    agent, llm, fake = make(tmp_path, [])
    out = agent.runtime.decide({"iteration": 5, "max_iterations": 5, "messages": [HumanMessage(content="hi")],
                                "tool_results": [], "run_id": "r"})
    assert out["selected_action"] == st.LIMIT_BLOCKED and "iteration" not in out
    assert llm.n_decisions == 0                                        # the LLM was not even called
    assert out["execution_log"][0]["status"] == "blocked"


def test_routing_boundaries(tmp_path):
    rt = AgentRuntime
    assert rt.route_after_tools({"iteration": 4, "max_iterations": 5}) == "decide"
    assert rt.route_after_tools({"iteration": 5, "max_iterations": 5}) == "finalize"
    assert rt.route_after_decide({"selected_action": st.CALL_TOOLS}) == "execute_tools"
    assert rt.route_after_decide({"selected_action": st.ASK_USER}) == "clarify"
    assert rt.route_after_decide({"selected_action": st.FINAL_ANSWER}) == "finalize"
    assert rt.route_after_decide({"selected_action": st.LIMIT_BLOCKED}) == "finalize"
    assert rt.route_after_decide({"selected_action": "llm_error"}) == "__end__"


def test_answer_on_the_fifth_decision_is_a_normal_completion(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, {"query": f"q{i}"})) for i in range(4)] + [say("Final on 5.")])
    r = agent.ask("x")
    assert r.status == st.COMPLETED and r.iterations == 5 and llm.n_plain == 0
    assert "limit of" not in r.response


def test_clarification_on_the_fifth_decision_waits_for_the_student(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, {"query": f"q{i}"})) for i in range(4)] + [ask("Which module?")])
    r = agent.ask("x")
    assert r.status == st.NEEDS_CLARIFICATION and r.iterations == 5 and r.response == "Which module?"


def test_the_last_decision_is_announced_to_the_model(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, {"query": f"q{i}"})) for i in range(4)] + [say("end")])
    agent.ask("x")
    tails = [m[-1].content for m in llm.decision_inputs]                 # the note is the LAST message of each decision
    assert all(f"Decision {i} of 5" in t for i, t in enumerate(tails, start=1))
    assert "LAST decision" in tails[4] and "LAST decision" not in tails[3]
    heads = {m[0].content for m in llm.decision_inputs}
    assert len(heads) == 1 and "Decision" not in heads.pop()           # constant system prompt: the server can reuse its prefix


@pytest.mark.parametrize("bad", [0, 6, -1, True, "5", 2.5])
def test_max_iterations_cannot_exceed_five_or_be_invalid(tmp_path, bad):
    with pytest.raises(ValueError):
        AdvisorAgent(llm=ScriptedLLM([]), tools=FakeTools().specs(), max_iterations=bad, log_path=None)


def test_a_lower_limit_is_respected(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, {"query": "a"}))] * 3 + [say("three max")], max_iterations=3)
    r = agent.ask("x")
    assert r.status == st.LIMIT_REACHED and llm.n_decisions == 3 and r.iterations == 3


def test_at_most_four_tool_calls_run_per_decision_and_all_calls_get_results(tmp_path):
    many = call(*[(RAG_TOOL, {"query": f"q{i}"}) for i in range(6)])
    agent, llm, fake = make(tmp_path, [many, say("done")])
    agent.ask("x")
    assert fake.count(RAG_TOOL) == MAX_CALLS_PER_DECISION == 4
    ai = [m for m in llm.decision_inputs[1] if getattr(m, "tool_calls", None)][0]
    answered = {m.tool_call_id for m in tool_msgs(llm.decision_inputs[1])}
    assert {c["id"] for c in ai.tool_calls} == answered                  # every tool_use has a tool_result


# ============================================================ LLM problems
def test_llm_failure_is_reported_without_crashing(tmp_path):
    agent, llm, fake = make(tmp_path, [RuntimeError("401 invalid x-api-key")])
    r = agent.ask("hello")
    assert r.status == st.ERROR and "could not get a decision from the language model" in r.response
    assert fake.total == 0 and r.log[-1]["status"] == "error"
    assert not agent.awaiting_clarification


def test_agent_works_again_after_an_llm_failure(tmp_path):
    agent, llm, fake = make(tmp_path, [RuntimeError("timeout"), say("Back again.")])
    assert agent.ask("one").status == st.ERROR
    assert agent.ask("two").response.startswith("Back again.")


def test_empty_final_answer_is_composed_from_the_results(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say(""), say("Composed from results.")])
    r = agent.ask("study tips")
    assert r.status == st.COMPLETED and "Composed from results." in r.response and llm.n_plain == 1


def test_composition_failure_still_returns_the_evidence(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS))] * 5 + [RuntimeError("down")])
    r = agent.ask("x")
    assert r.status == st.LIMIT_REACHED and "tool results are listed below" in r.response
    assert "time_management_and_planning.md" in r.response


# ============================================================ configuration
def test_missing_api_key_gives_a_clear_configuration_error(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    with pytest.raises(AgentConfigError) as e:
        build_default_llm()
    assert "ANTHROPIC_API_KEY" in str(e.value) and "Pro" in str(e.value) and ".env" in str(e.value)
    with pytest.raises(AgentConfigError):
        AdvisorAgent()                                                   # no injected LLM -> needs the key
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "   ")
    with pytest.raises(AgentConfigError):
        build_default_llm()


def test_model_and_key_come_from_configuration_without_any_network_call(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    monkeypatch.setattr(config, "LLM_MODEL", "my-test-model")
    llm = build_default_llm()
    assert llm.model == "my-test-model"
    with pytest.raises(AgentConfigError):
        build_default_llm(model="  ")
    assert build_default_llm(model="other-model").model == "other-model"


def test_injected_llm_needs_no_api_key(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    agent, llm, fake = make(tmp_path, [say("fine")])
    assert agent.ask("hi").status == st.COMPLETED


# ============================================================ state
def test_state_is_typed_and_json_serializable(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS), (ML_TOOL, ML_ARGS)), say("ok")])
    r = agent.ask("BBB 2014J study tips and prediction")
    s = r.state
    assert {"messages", "user_request", "iteration", "selected_action", "tool_results", "clarification",
            "final_response", "status"} <= set(s)
    dumped = json.dumps(serialize_state(s))
    back = json.loads(dumped)
    assert back["iteration"] == 2 and back["status"] == st.COMPLETED and back["messages"][0]["type"] == "human"
    assert any(m["tool_calls"] for m in back["messages"] if m["type"] == "ai")


def test_a_new_request_resets_counters_but_keeps_conversation_context(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("first answer"), say("second answer")])
    r1 = agent.ask("first question")
    r2 = agent.ask("second question")
    assert r1.iterations == 2 and r2.iterations == 1 and r2.tool_calls == []
    prior = [type(m).__name__ + ":" + str(m.content)[:14] for m in without_notes(llm.decision_inputs[2])[1:]]
    assert prior[0].startswith("HumanMessage:first questi") and prior[-1].startswith("HumanMessage:second quest")
    assert any(p.startswith("AIMessage:first answer") for p in prior)


def test_blank_input_does_not_call_the_model(tmp_path):
    agent, llm, fake = make(tmp_path, [])
    r = agent.ask("   ")
    assert r.status == st.ERROR and llm.n_decisions == 0


def test_graph_has_the_expected_nodes(tmp_path):
    agent, *_ = make(tmp_path, [])
    nodes = set(agent.graph.get_graph().nodes)
    assert {"decide", "execute_tools", "clarify", "finalize"} <= nodes


# ============================================================ logging
def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_decision_and_tool_call_is_logged(tmp_path):
    agent, llm, fake = make(tmp_path, [call((RAG_TOOL, RAG_ARGS), (GRAPH_TOOL, GRAPH_ARGS)), call((ML_TOOL, ML_ARGS)), say("ok")])
    r = agent.ask("BBB 2014J everything")
    entries = read_log(tmp_path / "agent_runs.jsonl")
    assert len(entries) == len(r.log) and entries == json.loads(json.dumps(r.log))
    assert len({e["run_id"] for e in entries}) == 1
    for e in entries:
        assert {"iteration", "action", "tool", "tool_input", "tool_output", "status", "error", "timestamp", "summary"} <= set(e)
        datetime.fromisoformat(e["timestamp"])
    decides = [e for e in entries if e["action"] == "decide"]
    assert [e["iteration"] for e in decides] == [1, 2, 3]
    assert decides[0]["tool"] == f"{RAG_TOOL},{GRAPH_TOOL}" and decides[2]["summary"] == "final answer"
    calls_ = [e for e in entries if e["action"] == "tool_call"]
    assert [e["tool"] for e in calls_] == [RAG_TOOL, GRAPH_TOOL, ML_TOOL] and all(e["status"] == "ok" for e in calls_)
    assert calls_[0]["tool_input"] == RAG_ARGS and calls_[1]["tool_output"]["prerequisites"] == ["NumPy Arrays", "Pandas DataFrames"]
    assert entries[-1]["action"] == "finalize"


def test_failed_tool_calls_are_logged_with_the_error(tmp_path):
    fake = FakeTools(rag=err_result("chroma_error: offline"))
    agent, llm, _ = make(tmp_path, [call((RAG_TOOL, RAG_ARGS)), say("sorry")], fake)
    agent.ask("tips")
    e = next(x for x in read_log(tmp_path / "agent_runs.jsonl") if x["action"] == "tool_call")
    assert e["status"] == "error" and e["error"] == "chroma_error: offline"


def test_log_masks_demographics_and_never_contains_secrets_or_passages(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-SECRET-KEY-123")
    fake = FakeTools()
    args = {**ML_ARGS, "gender": "F", "region": "Wales", "age_band": "0-35", "studied_credits": 60}
    agent, llm, _ = make(tmp_path, [call((ML_TOOL, args), (RAG_TOOL, RAG_ARGS)), say("ok")], fake)
    r = agent.ask("BBB 2014J, gender F, Wales, age 0-35, 60 credits, study tips and prediction")
    text = (tmp_path / "agent_runs.jsonl").read_text(encoding="utf-8")
    assert "SECRET-KEY" not in text
    assert '"gender": "<redacted>"' in text and "Wales" not in text and '"studied_credits": 60' in text
    assert "Plan your week" not in text                                  # passages are summarized, not dumped
    assert r.state["tool_results"][0]["args"]["gender"] == "F"          # the tool still received the real value
    assert fake.calls[ML_TOOL][0]["gender"] == "F"


def test_clarification_and_limit_are_logged(tmp_path):
    agent, llm, fake = make(tmp_path, [ask("Which module?")])
    agent.ask("predict")
    actions = [e["action"] for e in read_log(tmp_path / "agent_runs.jsonl")]
    assert actions == ["decide", "ask_user"]
    agent2, llm2, _ = make(tmp_path / "second", [call((RAG_TOOL, RAG_ARGS))] * 5 + [say("s")]) if (tmp_path / "second").mkdir() is None else (None,) * 3
    agent2.ask("x")
    entries = read_log(tmp_path / "second" / "agent_runs.jsonl")
    assert sum(e["action"] == "decide" for e in entries) == 5 and entries[-1]["status"] == st.LIMIT_REACHED


def test_default_logging_writes_to_the_project_log_location(tmp_path, monkeypatch):
    """The CLI and the Streamlit app use the default: logs/agent_runs.jsonl under config.LOG_DIR."""
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    llm = ScriptedLLM([call((RAG_TOOL, RAG_ARGS)), say("ok")])
    agent = AdvisorAgent(llm=llm, tools=FakeTools().specs())            # no log_path argument
    agent.ask("study tips")
    log = tmp_path / "logs" / "agent_runs.jsonl"
    assert log.exists() and [json.loads(x)["action"] for x in log.read_text(encoding="utf-8").splitlines()] == \
        ["decide", "tool_call", "decide", "finalize"]


def test_logging_can_be_disabled(tmp_path):
    llm = ScriptedLLM([say("x")])
    agent = AdvisorAgent(llm=llm, tools=FakeTools().specs(), log_path=None)
    assert agent.ask("hi").status == st.COMPLETED and not (tmp_path / "agent_runs.jsonl").exists()


# ============================================================ prompt
def test_system_prompt_states_the_rules(tmp_path):
    agent, llm, fake = make(tmp_path, [say("hi")])
    agent.ask("hello")
    sys_msg = llm.decision_inputs[0][0].content
    for needle in ("NOT a final course grade", "does NOT predict withdrawal", "Never guess or invent", "fewest tools",
                   "Ground every statement", "ask_user", "OPTIONAL", "REQUIRED code_module and code_presentation"):
        assert needle in sys_msg, needle
    assert "Decision 1 of 5" in llm.decision_inputs[0][-1].content          # announced in the trailing note, not the system prompt
    assert re.search(r"Early scenario", sys_msg) and re.search(r"Midterm scenario", sys_msg)
