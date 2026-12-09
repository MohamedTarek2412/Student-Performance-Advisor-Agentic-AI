"""Grounding of final answers (src/agent/final.py): unsupported claims, failed tools, missing and mixed evidence.

SIMULATED-LLM tests: the model's wording is scripted text; the grounding code under test is the real one.
"""
import pytest
from langchain_core.messages import HumanMessage

from src.agent import AdvisorAgent, state as st
from src.agent.final import NO_EVIDENCE, WORDING_NOTE, assemble_final, evidence_lines, unsupported_claims
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL
from src.schemas import error
from tests.agent_helpers import FakeTools, ScriptedLLM, call, err_result, graph_ok, ml_ok, rag_ok, say


def rec(tool, result, args=None, iteration=1):
    return {"iteration": iteration, "tool": tool, "args": args or {}, "result": result}


def state_of(results, student="Predict my performance in BBB 2014J"):
    return {"tool_results": results, "messages": [HumanMessage(content=student)], "max_iterations": 5}


# ---------------------------------------------------------------- unsupported claims
def test_a_predicted_value_that_no_tool_returned_is_flagged():
    s = state_of([rec(ML_TOOL, ml_ok(value=73.03))])
    out = assemble_final("Your score will be about 91 out of 100.", s)
    assert "91 out of 100 that no prediction result contains" in out
    assert "73.03 / 100" in out                                          # the real value stays in Evidence


def test_the_real_predicted_value_is_not_flagged():
    s = state_of([rec(ML_TOOL, ml_ok(value=73.03))])
    assert unsupported_claims("It is 73.03 out of 100.", s) == []
    assert unsupported_claims("Rounded: 73 / 100.", s) == []


def test_a_number_the_student_stated_is_not_flagged():
    s = state_of([], student="I scored 70/100 on my first assignment")
    assert unsupported_claims("You scored 70 out of 100 so far.", s) == []


def test_a_prediction_with_no_prediction_result_is_flagged():
    s = state_of([rec(RAG_TOOL, rag_ok())])
    assert unsupported_claims("You will probably get 85 out of 100.", s)


def test_an_unknown_document_name_is_flagged_and_a_returned_one_is_not():
    s = state_of([rec(RAG_TOOL, rag_ok())])
    warnings = unsupported_claims("See time_management_and_planning.md and also secret_guide.pdf.", s)
    assert len(warnings) == 1 and "no search returned" in warnings[0] and "secret_guide" not in warnings[0]


# ---------------------------------------------------------------- failed tools are never evidence
def test_failed_results_produce_no_evidence_and_say_so():
    s = state_of([rec(RAG_TOOL, err_result("chroma_error: down"))])
    out = assemble_final("Block study sessions in a calendar (time_management_and_planning.md).", s)
    assert "Evidence (from tools)" not in out
    assert NO_EVIDENCE in out and "chroma_error" in out
    assert "names a document that no search returned" in out     # the cited source is not verified


def test_a_failed_call_next_to_a_successful_one_contributes_nothing():
    results = [rec(GRAPH_TOOL, error("invalid_arguments: missing required ['query_type']")), rec(GRAPH_TOOL, graph_ok(),
               {"query_type": "prerequisites", "name": "Machine Learning Concepts"}, 2)]
    lines = evidence_lines(results)
    assert len(lines) == 2 and 'Graph confirmed that the topic "Machine Learning Concepts" exists' in lines[0]   # the topic was resolved
    assert "NumPy Arrays" in lines[1] and not any("invalid_arguments" in x for x in lines)


# ---------------------------------------------------------------- missing and mixed evidence
def test_a_conversation_without_tools_gets_no_grounding_notes():
    out = assemble_final("Hello! How can I help?", state_of([]))
    assert out == "Hello! How can I help?"


def test_mixed_evidence_lists_only_the_successful_results_and_labels_the_wording():
    s = state_of([rec(ML_TOOL, ml_ok()), rec(RAG_TOOL, err_result("embedding_error: model missing"))])
    out = assemble_final("About 73. Plan your week.", s)
    evidence = out.split("Evidence (from tools):")[1].split("Notes:")[0]
    assert "Prediction (early" in evidence and "Document:" not in evidence
    assert WORDING_NOTE in out and NO_EVIDENCE not in out
    assert "Document search failed (embedding_error: model missing); no result from it was used." in out


def test_limit_reached_still_lists_what_is_unresolved():
    s = state_of([rec(RAG_TOOL, err_result("chroma_error: down"))])
    s["clarification"] = "Which module are you in?"
    out = assemble_final("Could not finish.", s, limit_reached=True)
    assert "limit of 5 agent decisions" in out and "Which module are you in?" in out and NO_EVIDENCE in out


# ---------------------------------------------------------------- through the whole agent (scripted LLM, real graph)
def test_agent_answer_after_a_failed_search_is_labelled_as_unsupported(tmp_path):
    fake = FakeTools(rag=err_result("chroma_error: down"))
    llm = ScriptedLLM([call((RAG_TOOL, {"query": "study tips"})), say("Try the Pomodoro method for 25 minutes.")])
    agent = AdvisorAgent(llm=llm, tools=fake.specs(), log_path=tmp_path / "log.jsonl")
    r = agent.ask("How can I study better?")
    assert r.status == st.COMPLETED and "Evidence (from tools)" not in r.response
    assert NO_EVIDENCE in r.response and "Document search failed" in r.response


def test_agent_answer_that_invents_a_source_is_flagged(tmp_path):
    fake = FakeTools()
    llm = ScriptedLLM([call((RAG_TOOL, {"query": "sleep"})), say("According to sleep_secrets.md you need 12 hours.")])
    agent = AdvisorAgent(llm=llm, tools=fake.specs(), log_path=tmp_path / "log.jsonl")
    r = agent.ask("How much should I sleep?")
    assert "names a document that no search returned" in r.response and WORDING_NOTE in r.response
    assert r.response.count("sleep_secrets.md") == 1                    # only in the model's own wording, never in Evidence/Notes
    assert "Document: time_management_and_planning.md" in r.response    # the real retrieved source is still listed
