"""The real app.py, run headlessly with Streamlit's AppTest and a mocked (scripted) agent.

No browser, no API key, no network. The agent is the real AdvisorAgent with a scripted chat model
and canned tools, or a stub that raises, injected through session state before the first run.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.agent import AdvisorAgent
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL
from src.ui import logic as ui
from tests.agent_helpers import FakeTools, ScriptedLLM, ask, call, err_result, graph_ok, say

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def make_agent(script, fake=None):
    llm = ScriptedLLM(script)
    return AdvisorAgent(llm=llm, tools=(fake or FakeTools()).specs(), log_path=None), llm


def launch(agent=None, **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    if agent is not None:
        at.session_state["agent"] = agent
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def page_text(at: AppTest) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "code", "title"):
        parts += [str(e.value) for e in getattr(at, kind)]
    parts += [e.label for e in at.expander] + [b.label for b in at.button]
    return "\n".join(parts)


def chat(at: AppTest) -> list[tuple[str, str]]:
    return [(m.name, "\n".join(md.value for md in m.markdown)) for m in at.chat_message]


def send(at: AppTest, text: str) -> AppTest:
    return at.chat_input[0].set_value(text).run()


# ============================================================ first screen
def test_first_screen_shows_name_description_limitations_and_examples():
    agent, _ = make_agent([])
    at = launch(agent)
    assert not at.exception
    assert at.title[0].value == "Student Performance Advisor"
    text = page_text(at)
    assert "decides which of three tools" in text                       # short description
    assert "not final course grades" in text and "do not predict withdrawal" in text
    assert "sample demonstration content" in text                       # sample data is flagged up front
    assert "not saved" in text and "restarts" in text                   # honest about memory
    examples = [b for b in at.button if b.key and b.key.startswith("ex_main_")]
    assert [b.label for b in examples] == ui.EXAMPLES and not any(b.disabled for b in examples)
    assert at.chat_input[0].disabled is False and chat(at) == []
    assert at.session_state["messages"] == []


def test_new_conversation_button_is_disabled_on_an_empty_chat():
    at = launch(make_agent([])[0])
    assert next(b for b in at.button if b.label == "New conversation").disabled is True


# ============================================================ chat flow
def test_a_question_shows_user_and_assistant_messages_and_execution_details():
    agent, llm = make_agent([call((RAG_TOOL, {"query": "plan"})), say("Plan your week with a calendar.")])
    at = send(launch(agent), "How can I manage my time?")
    assert not at.exception
    msgs = chat(at)
    assert [r for r, _ in msgs] == ["user", "assistant"] and msgs[0][1] == "How can I manage my time?"
    assert "Plan your week with a calendar." in msgs[1][1]
    assert any(e.label == "Execution details: 2 / 5 decisions, 1 tool call" for e in at.expander)
    text = page_text(at)
    for needle in ("Retrieved sources", "time_management_and_planning.md", "Study documents (RAG)", "plan",
                   "Sample educational content was used", "**Decisions used:** 2 of 5"):
        assert needle in text, needle
    assert at.chat_input[0].disabled is False and at.session_state["pending_input"] is None


def test_rendered_execution_details_match_the_agent_log(tmp_path):
    import json
    llm = ScriptedLLM([call((RAG_TOOL, {"query": "q"}), (GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts"})),
                       say("done")])
    log_file = tmp_path / "log.jsonl"
    agent = AdvisorAgent(llm=llm, tools=FakeTools().specs(), log_path=log_file)
    at = send(launch(agent), "study tips and prerequisites")
    entries = [json.loads(x) for x in log_file.read_text(encoding="utf-8").splitlines()]
    n_dec = max(e["iteration"] for e in entries if e["action"] == "decide")
    n_calls = sum(e["action"] == "tool_call" for e in entries)
    assert any(e.label == f"Execution details: {n_dec} / 5 decisions, {n_calls} tool calls" for e in at.expander)
    text = page_text(at)
    for e in entries:                                                  # every logged step is shown, in order
        assert f"#{e['iteration']} {e['action']}" in text
    assert "time_management_and_planning.md" in text and "Machine Learning Concepts" in text


def test_execution_panel_shows_prediction_graph_and_sources_together():
    agent, _ = make_agent([call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"}),
                                (RAG_TOOL, {"query": "q"}),
                                (GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts"})), say("done")])
    at = send(launch(agent), "BBB 2014J: predict, tips and prerequisites")
    text = page_text(at)
    assert "early scenario (day 0), estimated **73.03 / 100**" in text and "not a final grade" in text
    assert "NumPy Arrays -> Pandas DataFrames -> Machine Learning Concepts   (prerequisite, distance 2)" in text
    assert "Knowledge-graph relationships" in text and "Performance prediction (ML)" in text
    assert "| 1 | Knowledge graph (Neo4j) | prerequisites: Machine Learning Concepts | ok |" in text


def test_answer_without_tools_says_so():
    at = send(launch(make_agent([say("Hello! Ask me about studying.")])[0]), "Hi")
    assert "No tools were needed for this answer." in page_text(at)
    assert any(e.label == "Execution details: 1 / 5 decisions, 0 tool calls" for e in at.expander)


def test_dollar_signs_in_answers_are_not_rendered_as_math():
    at = send(launch(make_agent([say("It costs $5 or $10.")])[0]), "price?")
    assert "\\$5" in chat(at)[1][1]


def test_secrets_never_appear_on_the_page(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-SECRET-KEY-123")
    monkeypatch.setattr(config, "NEO4J_PASSWORD", "hunter2-password")
    fake = FakeTools(rag=err_result("chroma_error: db at C:/secret/path failed"))
    at = send(launch(make_agent([call((RAG_TOOL, {"query": "q"})), say("sorry")], fake)[0]), "tips")
    text = page_text(at)
    assert "SECRET-KEY" not in text and "hunter2" not in text and "Traceback" not in text


# ============================================================ clarification
def test_clarification_is_shown_naturally_and_the_reply_resumes_the_same_request():
    agent, llm = make_agent([ask("Which module and presentation are you in?"),
                             call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"})),
                             say("Here is your estimate.")])
    at = send(launch(agent), "Can you predict my performance?")
    msgs = chat(at)
    assert msgs[1][0] == "assistant" and msgs[1][1].startswith("Which module and presentation are you in?")
    assert any("continues the same request" in i.value for i in at.info)         # banner explains what happens next
    assert at.chat_input[0].placeholder == "Type your answer..." and agent.awaiting_clarification
    assert any(e.label == "Execution details: 1 / 5 decisions, 0 tool calls" for e in at.expander)

    at = send(at, "BBB, 2014J")
    msgs = chat(at)
    assert [r for r, _ in msgs] == ["user", "assistant", "user", "assistant"] and msgs[2][1] == "BBB, 2014J"
    assert "Here is your estimate." in msgs[3][1]
    assert llm.n_decisions == 3 and agent.state["iteration"] == 3                  # same request: counter carried over
    assert any(e.label == "Execution details: 3 / 5 decisions, 1 tool call" for e in at.expander)
    assert not any("continues the same request" in i.value for i in at.info)       # banner gone once answered
    assert at.chat_input[0].placeholder.startswith("Ask about")
    # the earlier question stays in the history with its own details
    assert any(e.label == "Execution details: 1 / 5 decisions, 0 tool calls" for e in at.expander)


def test_a_question_after_a_finished_request_starts_a_fresh_request():
    agent, llm = make_agent([say("first"), say("second")])
    at = send(launch(agent), "one")
    at = send(at, "two")
    assert [e.label for e in at.expander if e.label.startswith("Execution")] == [
        "Execution details: 1 / 5 decisions, 0 tool calls"] * 2
    assert llm.n_decisions == 2


# ============================================================ examples and reset
def test_clicking_an_example_asks_that_question():
    agent, llm = make_agent([call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts"})), say("Learn pandas first.")])
    at = launch(agent)
    at.button(key="ex_main_2").click().run()
    assert not at.exception and chat(at)[0] == ("user", ui.EXAMPLES[2])
    assert "Learn pandas first." in chat(at)[1][1]


def test_examples_move_to_the_sidebar_after_the_conversation_starts():
    at = send(launch(make_agent([say("hi")])[0]), "hello")
    assert not any(b.key and b.key.startswith("ex_main_") for b in at.button)
    side = [b for b in at.sidebar.button if b.key and b.key.startswith("ex_side_")]
    assert len(side) == len(ui.EXAMPLES)


def test_new_conversation_clears_the_chat_and_the_agent_context():
    agent, llm = make_agent([ask("Which module?"), say("fresh start")])
    at = send(launch(agent), "predict")
    assert agent.awaiting_clarification
    next(b for b in at.button if b.label == "New conversation").click().run()
    assert chat(at) == [] and at.session_state["messages"] == [] and not agent.awaiting_clarification
    assert not any("continues the same request" in i.value for i in at.info)
    assert [b.key for b in at.button if b.key and b.key.startswith("ex_main_")] != []        # welcome screen is back
    at = send(at, "hello")
    assert any(e.label == "Execution details: 1 / 5 decisions, 0 tool calls" for e in at.expander)   # counter reset
    assert llm.n_decisions == 2


# ============================================================ submit protocol
def test_a_queued_message_is_processed_once_and_input_is_locked_meanwhile():
    agent, llm = make_agent([say("only once")])
    at = launch(agent, messages=[{"role": "user", "content": "queued q", "kind": "user", "trace": None, "issues": []}],
                pending_input="queued q")
    assert not at.exception and llm.n_decisions == 1                          # the pending message was run exactly once
    assert [r for r, _ in chat(at)] == ["user", "assistant"] and at.session_state["pending_input"] is None
    at.run()                                                                    # further reruns must not resend it
    assert llm.n_decisions == 1


def test_controls_are_locked_while_the_agent_is_working(monkeypatch):
    """The chat box, example buttons and 'New conversation' are created disabled BEFORE the agent runs,
    so a second submit or click cannot start a duplicate request. The agent step is halted here to
    inspect the page exactly as the student sees it while waiting."""
    def halt(ss):
        raise RuntimeError("halted while the agent is working")
    monkeypatch.setattr(ui, "process_pending", halt)
    agent, llm = make_agent([say("x")])
    at = launch(agent, messages=[{"role": "user", "content": "q", "kind": "user", "trace": None, "issues": []}], pending_input="q")
    assert at.chat_input[0].disabled is True
    assert next(b for b in at.button if b.label == "New conversation").disabled is True
    assert all(b.disabled for b in at.sidebar.button if b.key and b.key.startswith("ex_side_"))
    assert llm.n_decisions == 0


# ============================================================ errors
def test_missing_api_key_disables_chat_and_explains_how_to_fix_it(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    at = launch()                                                              # no agent injected: real start-up path
    assert not at.exception
    err = " ".join(e.value for e in at.error)
    assert "ANTHROPIC_API_KEY" in err and ".env" in err and "Restart" in err and "Pro" in err
    assert at.chat_input[0].disabled is True
    assert all(b.disabled for b in at.button if b.key and b.key.startswith("ex_main_"))


class RaisingAgent:
    max_iterations = 5
    awaiting_clarification = False

    def ask(self, text):
        raise RuntimeError("password=hunter2 Traceback (most recent call last) sk-ant-SECRET")

    def reset(self):
        pass


def test_agent_exceptions_are_shown_as_a_friendly_message():
    at = send(launch(RaisingAgent()), "hello")
    assert not at.exception                                                    # the app itself did not crash
    shown = " ".join(e.value for e in at.error)
    assert shown == ui.GENERIC_ERROR and "hunter2" not in page_text(at) and "Traceback" not in page_text(at)
    assert at.chat_input[0].disabled is False                                  # the student can try again


@pytest.mark.parametrize("error,fragment", [
    ("neo4j_unavailable: cannot reach Neo4j", "docker compose up -d"),
    ("graph_not_initialized: empty", "seed_graph.py"),
])
def test_neo4j_problems_are_explained_with_a_fix(error, fragment):
    fake = FakeTools(graph=err_result(error))
    at = send(launch(make_agent([call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "x"})), say("The graph is unavailable.")], fake)[0]), "prereqs?")
    warnings = " ".join(w.value for w in at.warning)
    assert fragment in warnings and "Knowledge graph (Neo4j)" in warnings
    assert "failed (neo4j_unavailable)" in page_text(at) or "failed (graph_not_initialized)" in page_text(at)


def test_missing_chroma_collection_is_explained_with_a_fix():
    fake = FakeTools(rag=err_result("collection_not_found: no database"))
    at = send(launch(make_agent([call((RAG_TOOL, {"query": "q"})), say("No documents.")], fake)[0]), "tips")
    assert "ingest_docs.py" in " ".join(w.value for w in at.warning)


def test_missing_model_files_are_explained_with_a_fix():
    fake = FakeTools(ml=err_result("model_not_trained: models/oulad_early.joblib not found"))
    agent, _ = make_agent([call((ML_TOOL, {"code_module": "BBB", "code_presentation": "2014J"})), say("No prediction.")], fake)
    at = send(launch(agent), "BBB 2014J predict")
    assert "train_oulad_model.py" in " ".join(w.value for w in at.warning)


def test_a_failed_language_model_call_shows_a_hint_and_keeps_the_app_usable():
    agent, llm = make_agent([RuntimeError("AuthenticationError: invalid x-api-key"), say("works now")])
    at = send(launch(agent), "hello")
    assert not at.exception and "could not get a decision" in " ".join(e.value for e in at.error)
    assert at.chat_input[0].disabled is False
    at = send(at, "again")
    assert "works now" in chat(at)[-1][1]


# ============================================================ service check
def test_service_check_button_reports_readiness_and_fixes(monkeypatch):
    monkeypatch.setattr(ui, "service_status", lambda: {
        "Language model": {"ok": True, "detail": "model m", "fix": ""},
        "Knowledge graph (Neo4j)": {"ok": False, "detail": "neo4j_unavailable", "fix": "Start Neo4j with `docker compose up -d`."}})
    at = launch(make_agent([])[0])
    next(b for b in at.button if b.label == "Run check").click().run()
    assert any("Language model" in s.value for s in at.success)
    assert any("docker compose up -d" in w.value for w in at.warning)
