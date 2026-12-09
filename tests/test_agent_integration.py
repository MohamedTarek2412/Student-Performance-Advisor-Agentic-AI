"""Agent + the REAL tools (isolated test data), and the CLI.

LLM decisions are scripted (no paid API). The tools are the project's real ML, RAG and Neo4j
implementations pointed at throw-away resources: a synthetic-OULAD model in a temp folder, a temp
ChromaDB with a local test embedder, and a `test_<random>` Neo4j namespace (skipped without Neo4j).
"""
import json
import uuid

import pytest
from chromadb.api.client import SharedSystemClient

from src import config
from src.agent import AdvisorAgent, state as st
from src.agent.cli import format_log, main, run_cli, usage_summary
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL, ToolConfig
from src.tools import graph_tool, oulad_ml_tool, rag_tool
from tests.agent_helpers import FakeTools, ScriptedLLM, ask, call, say
from tests.oulad_fixtures import write_synthetic_oulad
from tests.rag_helpers import HashingEmbedder

DOCS = {
    "time_management.md": "---\ntitle: Time Management (Test)\n---\n# Time Management\n\n"
                          + " ".join(["Use a calendar planner to schedule deadlines and use timeboxing for each task."] * 6),
    "sleep.txt": " ".join(["Sleep consolidates memory so keep a regular bedtime when you study."] * 6),
}
NEO4J_UP = graph_tool.check_connection()["status"] == "ok"


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    root = tmp_path_factory.mktemp("agent_real")
    models = root / "models"
    oulad_ml_tool.train_models(data_dir=write_synthetic_oulad(root / "oulad"), model_dir=models)
    docs = root / "docs"
    docs.mkdir()
    for n, t in DOCS.items():
        (docs / n).write_text(t, encoding="utf-8")
    emb = HashingEmbedder()
    r = rag_tool.ingest_documents(docs, collection_name="agent_test_docs", chroma_path=root / "chroma",
                                  embedder=emb, chunk_size=300, chunk_overlap=40)
    assert r["status"] == "ok"
    ns = None
    if NEO4J_UP:
        ns = f"test_{uuid.uuid4().hex[:10]}"
        assert graph_tool.initialize_graph(namespace=ns)["status"] == "ok"
    cfg = ToolConfig(model_dir=models, chroma_path=root / "chroma", collection="agent_test_docs", embedder=emb,
                     graph_namespace=ns)
    yield cfg
    SharedSystemClient.clear_system_cache()
    if ns:
        assert ns.startswith("test_")
        graph_tool._write(graph_tool.Neo4jSettings.from_config(), graph_tool.Q_DELETE_NAMESPACE, {"ns": ns})


def make(real, tmp_path, script, **kw):
    llm = ScriptedLLM(script)
    agent = AdvisorAgent(llm=llm, tool_config=real, log_path=tmp_path / "log.jsonl", **kw)
    return agent, llm


def tool_data(result, tool):
    return next(t for t in result.state["tool_results"] if t["tool"] == tool)["result"]


# ============================================================ ML scenarios through the agent
def test_early_scenario_is_selected_when_no_scores_are_given(real, tmp_path):
    agent, llm = make(real, tmp_path, [call((ML_TOOL, {"code_module": "AAA", "code_presentation": "2013J"})), say("ok")])
    r = agent.ask("I am in module AAA, presentation 2013J, and the module has not started. Predict my performance.")
    res = tool_data(r, ML_TOOL)
    assert res["status"] == "ok" and res["data"]["scenario"] == "early" and res["data"]["prediction_day"] == 0
    assert "Low-confidence" in r.response and "not a final course grade" in r.response


def test_midterm_scenario_is_selected_when_scores_are_given(real, tmp_path):
    args = {"code_module": "AAA", "code_presentation": "2013J", "n_submitted": 3, "score_mean": 70}
    agent, llm = make(real, tmp_path, [call((ML_TOOL, args)), say("ok")])
    r = agent.ask("Module AAA presentation 2013J. I have submitted 3 assignments with an average score of 70.")
    d = tool_data(r, ML_TOOL)["data"]
    assert d["scenario"] == "midterm" and d["prediction_day"] == 100 and 0 <= d["predicted_future_assessment_performance"] <= 100
    assert "Moderate-confidence" in r.response


def test_only_one_midterm_field_leads_to_a_clarification_not_a_guess(real, tmp_path):
    first = {"code_module": "AAA", "code_presentation": "2013J", "score_mean": 70}
    agent, llm = make(real, tmp_path, [call((ML_TOOL, first)), ask("How many assignments have you submitted so far?"),
                                       call((ML_TOOL, {**first, "n_submitted": 3})), say("done")])
    r1 = agent.ask("AAA 2013J, my average score so far is 70. Predict my future performance.")
    err = tool_data(r1, ML_TOOL)
    assert err["status"] == "error" and err["error"].startswith("missing_fields") and "n_submitted" in err["error"]
    assert r1.status == st.NEEDS_CLARIFICATION and "submitted" in r1.response
    r2 = agent.ask("3 assignments")
    assert r2.status == st.COMPLETED and r2.iterations == 4
    assert [t["status"] for t in r2.tool_calls] == ["error", "ok"]
    assert r2.state["tool_results"][-1]["result"]["data"]["scenario"] == "midterm"


def test_explicit_scenario_is_respected_and_ignored_fields_are_reported(real, tmp_path):
    args = {"code_module": "AAA", "code_presentation": "2013J", "n_submitted": 2, "score_mean": 65, "scenario": "early"}
    agent, llm = make(real, tmp_path, [call((ML_TOOL, args)), say("ok")])
    r = agent.ask("AAA 2013J, I submitted 2 assignments averaging 65, but give me the early estimate.")
    d = tool_data(r, ML_TOOL)["data"]
    assert d["scenario"] == "early" and set(d["ignored_fields"]) == {"n_submitted", "score_mean"}


def test_invalid_module_is_a_tool_error_the_model_can_explain(real, tmp_path):
    agent, llm = make(real, tmp_path, [call((ML_TOOL, {"code_module": "QQQ", "code_presentation": "2013J"})), say("Unknown module.")])
    r = agent.ask("Predict for module QQQ 2013J")
    res = tool_data(r, ML_TOOL)
    assert res["status"] == "error" and res["error"].startswith("invalid_values") and r.status == st.COMPLETED
    assert "Prediction failed (invalid_values" in r.response


def test_agent_prediction_equals_the_tool_called_directly(real, tmp_path):
    args = {"code_module": "AAA", "code_presentation": "2013J", "n_submitted": 3, "score_mean": 70}
    agent, llm = make(real, tmp_path, [call((ML_TOOL, args)), say("ok")])
    r = agent.ask("AAA 2013J: 3 assignments, average 70")
    direct = oulad_ml_tool.predict_future_assessment({k: float(v) if isinstance(v, int) else v for k, v in args.items()},
                                                     model_dir=real.model_dir)
    assert tool_data(r, ML_TOOL) == direct                              # envelope passed through untouched


# ============================================================ RAG through the agent
def test_rag_results_keep_their_source_metadata(real, tmp_path):
    agent, llm = make(real, tmp_path, [call((RAG_TOOL, {"query": "calendar planner deadlines", "top_k": 2})), say("Plan with a calendar.")])
    r = agent.ask("How do I plan my deadlines?")
    res = tool_data(r, RAG_TOOL)["data"]["results"]
    assert res[0]["source"] == "time_management.md" and res[0]["title"] == "Time Management (Test)" and res[0]["chunk_id"]
    assert "time_management.md" in r.response and "passage" in r.response


def test_rag_failure_is_reported_when_the_collection_is_missing(real, tmp_path):
    cfg = ToolConfig(chroma_path=real.chroma_path, collection="does_not_exist", embedder=real.embedder)
    llm = ScriptedLLM([call((RAG_TOOL, {"query": "study tips"})), say("The study documents are unavailable.")])
    agent = AdvisorAgent(llm=llm, tool_config=cfg, log_path=None)
    r = agent.ask("study tips")
    assert tool_data(r, RAG_TOOL)["error"].startswith("collection_not_found")
    assert "Document search failed (collection_not_found" in r.response


# ============================================================ graph through the agent
needs_neo4j = pytest.mark.skipif(not NEO4J_UP, reason="Neo4j is not running")


@needs_neo4j
def test_graph_results_keep_relationship_context(real, tmp_path):
    agent, llm = make(real, tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concepts", "max_depth": 4})), say("ok")])
    r = agent.ask("What must I learn before Machine Learning Concepts?")
    rows = tool_data(r, GRAPH_TOOL)["data"]["prerequisites"]
    py = next(x for x in rows if x["name"] == "Python Data Structures")
    assert py["path"] == ["Python Data Structures", "NumPy Arrays", "Pandas DataFrames", "Machine Learning Concepts"] and py["distance"] == 3
    assert "Python Data Structures (distance 3, path:" in r.response


@needs_neo4j
@pytest.mark.parametrize("args,expect", [
    ({"query_type": "resources", "name": "Pandas DataFrames"}, "Sample Tutorial: Working with Pandas DataFrames"),
    ({"query_type": "topics_covered", "name": "Linear Algebra"}, "covers 6 topics"),
    ({"query_type": "dependents", "name": "Perceptron", "max_depth": 1}, "Multilayer Perceptrons"),
    ({"query_type": "related", "name": "Statistical Regression"}, "Linear Regression for Prediction [RELATED_TO]"),
    ({"query_type": "search", "name": "neural"}, "Neural Networks"),
])
def test_every_graph_query_type_works_through_the_agent(real, tmp_path, args, expect):
    agent, llm = make(real, tmp_path, [call((GRAPH_TOOL, args)), say("ok")])
    r = agent.ask("graph question")
    assert tool_data(r, GRAPH_TOOL)["status"] == "ok" and expect in r.response


@needs_neo4j
def test_unknown_topic_error_and_suggestions_reach_the_model(real, tmp_path):
    agent, llm = make(real, tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Machine Learning Concept"}))])
    r = agent.ask("prerequisites of Machine Learning Concept")
    fed = [m for m in r.state["messages"] if m.type == "tool"][0]              # the real structured error from Neo4j
    assert "did you mean" in json.loads(fed.content)["error"] and "Machine Learning Concepts" in fed.content
    assert r.status == st.NEEDS_CLARIFICATION and "Machine Learning Concepts" in r.response     # and the student is asked


def test_unavailable_neo4j_does_not_stop_the_other_tools(real, tmp_path):
    bad = graph_tool.Neo4jSettings("bolt://127.0.0.1:1", "neo4j", "x", "neo4j")
    cfg = ToolConfig(model_dir=real.model_dir, chroma_path=real.chroma_path, collection=real.collection,
                     embedder=real.embedder, neo4j_settings=bad)
    llm = ScriptedLLM([call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Perceptron"}),
                            (RAG_TOOL, {"query": "sleep and memory"})), say("Partial answer.")])
    agent = AdvisorAgent(llm=llm, tool_config=cfg, log_path=None)
    r = agent.ask("prerequisites of Perceptron and sleep tips")
    assert [t["status"] for t in r.tool_calls] == ["error", "ok"] and r.status == st.COMPLETED
    assert "Knowledge-graph query failed (neo4j_unavailable" in r.response and "sleep.txt" in r.response


def test_raw_cypher_cannot_be_sent_through_the_agent(real, tmp_path):
    evil = {"query_type": "prerequisites", "name": "x", "cypher": "MATCH (n) DETACH DELETE n"}
    agent, llm = make(real, tmp_path, [call((GRAPH_TOOL, evil)), say("trying again"),   # nudged once to fix the call
                                       say("refused")])                                 # then gives up: final answer
    r = agent.ask("run this cypher")
    assert r.status == st.COMPLETED and r.iterations == 3
    assert tool_data(r, GRAPH_TOOL)["error"].startswith("invalid_arguments")


# ============================================================ end to end, all real tools
@needs_neo4j
def test_end_to_end_multi_tool_conversation(real, tmp_path):
    ml_args = {"code_module": "AAA", "code_presentation": "2013J"}
    agent, llm = make(real, tmp_path, [
        ask("Which module and presentation are you in?"),
        call((ML_TOOL, ml_args), (RAG_TOOL, {"query": "calendar planner deadlines"}),
             (GRAPH_TOOL, {"query_type": "resources", "name": "Pandas DataFrames", "level": "intermediate"})),
        say("Here is your plan.")])
    r1 = agent.ask("Predict my performance, give me time-management tips and resources for pandas.")
    assert r1.status == st.NEEDS_CLARIFICATION
    r2 = agent.ask("AAA 2013J")
    assert r2.status == st.COMPLETED and r2.iterations == 3
    assert sorted(t["tool"] for t in r2.tool_calls) == sorted([ML_TOOL, RAG_TOOL, GRAPH_TOOL])
    assert {t["status"] for t in r2.tool_calls} == {"ok"} and len({t["iteration"] for t in r2.tool_calls}) == 1
    for needle in ("Prediction (early scenario", "time_management.md", "Sample Tutorial: Working with Pandas DataFrames",
                   "not a final course grade", "does not predict withdrawal", "sample demonstration content"):
        assert needle in r2.response, needle
    log = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["action"] for e in log].count("decide") == 3 and [e["action"] for e in log].count("tool_call") == 3
    assert {e["run_id"] for e in log} == {r2.state["run_id"]}


# ============================================================ CLI
def fake_agent(tmp_path, script):
    llm = ScriptedLLM(script)
    return AdvisorAgent(llm=llm, tools=FakeTools().specs(), log_path=None), llm


def run(agent, inputs, **kw):
    out, it = [], iter(inputs)
    def input_fn(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError
    code = run_cli(agent, input_fn=input_fn, output_fn=out.append, **kw)
    return code, "\n".join(out)


def test_cli_answers_and_shows_the_tool_usage_summary(tmp_path):
    agent, llm = fake_agent(tmp_path, [call(("search_knowledge_base", {"query": "plan"})), say("Plan weekly.")])
    code, out = run(agent, ["How should I plan?", "quit"])
    assert code == 0 and "Advisor:\nPlan weekly." in out
    assert "[decisions 2/5 | status: completed | tools: search_knowledge_base[ok]]" in out


def test_cli_displays_clarifications_and_accepts_follow_ups(tmp_path):
    agent, llm = fake_agent(tmp_path, [ask("Which module are you in?"), say("Thanks, here is the answer.")])
    code, out = run(agent, ["predict me", "BBB 2014J", "quit"])
    assert "Advisor needs more information: Which module are you in?" in out and "Thanks, here is the answer." in out
    assert "[decisions 2/5 | status: completed | tools: none]" in out


def test_cli_verbose_shows_the_execution_log(tmp_path):
    agent, llm = fake_agent(tmp_path, [call(("query_knowledge_graph", {"query_type": "schema"})), say("ok")])
    code, out = run(agent, ["describe the graph", "quit"], verbose=True)
    assert "Execution log:" in out and "#1 decide query_knowledge_graph" in out and "#1 tool_call query_knowledge_graph [ok]" in out
    assert "#2 finalize" in out


def test_cli_new_command_ignores_blank_lines_and_exits_on_eof(tmp_path):
    agent, llm = fake_agent(tmp_path, [say("a"), say("b")])
    code, out = run(agent, ["hello", "", "new", "again"])               # ends with EOF
    assert code == 0 and "Started a new conversation." in out and out.count("Advisor:") == 2


def test_cli_single_question_mode(tmp_path):
    agent, llm = fake_agent(tmp_path, [ask("Which module?"), say("Done.")])
    code, out = run(agent, ["BBB 2014J"], first_question="predict", interactive=False)
    assert code == 0 and "Which module?" in out and "Done." in out


def test_cli_reports_llm_errors_with_a_nonzero_exit_in_single_question_mode(tmp_path):
    agent, llm = fake_agent(tmp_path, [RuntimeError("down")])
    code, out = run(agent, [], first_question="hi", interactive=False)
    assert code == 1 and "could not get a decision" in out


def test_cli_main_reports_missing_api_key(monkeypatch, capsys):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    assert main(["hello"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_cli_main_rejects_an_invalid_iteration_limit(monkeypatch, capsys):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    assert main(["--max-iterations", "9", "hello"]) == 2
    assert "max_iterations" in capsys.readouterr().err


def test_cli_helpers_format_results(tmp_path):
    agent, llm = fake_agent(tmp_path, [call(("search_knowledge_base", {"query": "x"})), say("ok")])
    r = agent.ask("q")
    assert usage_summary(r, 5) == "[decisions 2/5 | status: completed | tools: search_knowledge_base[ok]]"
    lines = format_log(r.log)
    assert lines[0].startswith("  #1 decide search_knowledge_base [ok]") and any("tool_call" in x for x in lines)


@needs_neo4j
def test_a_subject_name_in_a_topic_query_is_explained_and_the_retry_reaches_topics_covered(real, tmp_path):
    """Seen live: 'prerequisites of Python programming' failed with topic_not_found because Python Programming is a SUBJECT."""
    agent, llm = make(real, tmp_path, [
        call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Python programming"})),
        say("That did not work, let me look again."),
        call((GRAPH_TOOL, {"query_type": "topics_covered", "name": "Python Programming"})),
        say("The subject covers these topics.")])
    r = agent.ask("Find the prerequisite topics required before learning Python programming.")
    first, second = [t["result"] for t in r.state["tool_results"]]
    assert first["error"].startswith("wrong_query_type") and "subject" in first["error"].lower()
    assert first["data"]["valid_example"] == {"query_type": "topics_covered", "name": "Python Programming"}
    assert second["status"] == "ok" and r.state["retry_count"] == 1 and r.iterations == 4
    assert "Python Basics" in r.response                                  # real topics of the subject, from Neo4j


@needs_neo4j
def test_topics_covered_by_a_real_subject_includes_real_prerequisite_edges(real, tmp_path):
    agent, llm = make(real, tmp_path, [call((GRAPH_TOOL, {"query_type": "topics_covered", "name": "Python Programming"})), say("ok")])
    r = agent.ask("What does the Python Programming subject cover?")
    d = tool_data(r, GRAPH_TOOL)["data"]
    edges = {e["topic"]: e["requires"] for e in d["prerequisite_edges"]}
    assert d["prerequisite_edges_complete"] is True and edges["Pandas DataFrames"] == ["NumPy Arrays"]
    assert edges["Control Flow"] == ["Python Basics"] and "Python Basics" not in edges     # a root topic has no prerequisites
    assert "Direct prerequisites among them:" in r.response and "Pandas DataFrames requires NumPy Arrays" in r.response


@needs_neo4j
def test_a_topic_without_prerequisites_is_confirmed_through_the_whole_agent(real, tmp_path):
    """Real Neo4j and real adapters; only the model is scripted. The topic exists and has no prerequisites."""
    agent, llm = make(real, tmp_path, [call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Python Basics"})),
                                       say("Python Basics has no prerequisites in the graph.")])
    r = agent.ask('Use only the Neo4j knowledge graph. Find the Topic named exactly "Python Basics" and its prerequisites.')
    d = tool_data(r, GRAPH_TOOL)["data"]
    assert d["topic"]["name"] == "Python Basics" and d["n_results"] == 0 and d["topic_found"] is True
    sent = json.loads([m for m in llm.decision_inputs[1] if m.type == "tool"][0].content)          # what the model received
    assert sent["data"]["topic"]["name"] == "Python Basics" and "exists in the graph" in sent["data"]["topic_note"]
    assert 'Graph confirmed that the topic "Python Basics" exists' in r.response
    assert "No prerequisite relationships were returned within depth 3." in r.response
    assert "does not exist" not in r.response and r.status == st.COMPLETED


@needs_neo4j
def test_a_topic_name_used_with_topics_covered_is_not_reported_missing_by_the_agent(real, tmp_path):
    """The live failure: topics_covered('Python Basics') used to end in 'The knowledge graph has no topic called Python Basics'."""
    agent, llm = make(real, tmp_path, [call((GRAPH_TOOL, {"query_type": "topics_covered", "name": "Python Basics"})),
                                       say("That query type does not fit; trying another."),
                                       call((GRAPH_TOOL, {"query_type": "prerequisites", "name": "Python Basics"})),
                                       say("Python Basics exists and has no prerequisites.")])
    r = agent.ask("Find the topic Python Basics and tell me everything the graph knows about it.")
    first, second = [t["result"] for t in r.state["tool_results"]]
    assert first["error"].startswith("wrong_query_type") and "is a topic (it exists in the graph)" in first["error"]
    assert first["data"]["topic_found"] is True and second["status"] == "ok"
    assert r.status == st.COMPLETED and r.iterations == 4 and "no topic called" not in r.response
    assert 'Graph confirmed that the topic "Python Basics" exists' in r.response
