"""UI logic for the Streamlit app (no Streamlit import, so it is unit-testable).

The UI never re-implements agent behaviour: it calls `AdvisorAgent.ask()`, which already resumes
a pending clarification with the iteration counter carried over. This module only manages the
chat transcript, the "submit once" protocol, and the student-friendly presentation of results
and errors (never passwords, API keys or stack traces).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, MutableMapping

from src import config
from src.agent import AdvisorAgent, AgentConfigError, AgentResult
from src.agent import llm as llm_cfg
from src.agent import state as agent_state
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL
from src.logging_utils import get_logger
from src.tools import graph_tool, rag_tool

logger = get_logger(__name__)

APP_NAME = "Student Performance Advisor"
DESCRIPTION = ("Ask about your academic performance, what to study first, and how to study better. "
               "An AI agent decides which of three tools to use for each question: a performance "
               "predictor, a study-advice document search, and an educational knowledge graph.")
PREDICTION_LIMITS = ("Predictions estimate **Future Assessment Performance** (the weighted mean of future "
                     "TMA/CMA scores, 0-100). They are **not final course grades** and **do not predict "
                     "withdrawal or dropout**. They are only valid for students who stay enrolled and keep "
                     "submitting assignments, and early (pre-start) estimates are rough.")
SAMPLE_NOTICE = ("The study documents and the knowledge graph are **sample demonstration content**, not "
                 "authoritative academic sources or an official curriculum.")
MEMORY_NOTICE = ("Conversation memory lasts only while this page stays open. It is not saved, and it is "
                 "cleared by 'New conversation' or when the app restarts.")
EXAMPLES = [
    "Predict my performance for module BBB, presentation 2014J, before it starts.",
    "I submitted 3 assignments averaging 70 in module AAA, 2013J. How will I do next?",
    "What should I learn before Machine Learning Concepts?",
    "Which learning resources help me with Pandas DataFrames?",
    "What topics does the Linear Algebra subject cover?",
    "How can I manage my study time better?",
]
TOOL_LABELS = {ML_TOOL: "Performance prediction (ML)", RAG_TOOL: "Study documents (RAG)",
               GRAPH_TOOL: "Knowledge graph (Neo4j)"}
MAX_INPUT_CHARS = 1500
GENERIC_ERROR = ("Something went wrong while the advisor was working on your question. Please try again. "
                 "If it keeps happening, check the terminal where the app is running.")

# infrastructure problems shown to the student with a way to fix them (code -> message)
FRIENDLY = {
    "neo4j_unavailable": ("The knowledge graph (Neo4j) is not running. Start it with `docker compose up -d` and ask again.",),
    "neo4j_auth_failed": ("Neo4j rejected the login. Check NEO4J_USER and NEO4J_PASSWORD in `.env`, then restart the app.",),
    "invalid_config": ("The Neo4j connection settings are invalid. Check NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD in `.env`.",),
    "graph_not_initialized": ("The knowledge graph is empty. Load it with `python scripts/seed_graph.py`.",),
    "collection_not_found": ("The study-document index has not been built. Run `python scripts/ingest_docs.py`.",),
    "collection_empty": ("The study-document index is empty. Run `python scripts/ingest_docs.py`.",),
    "embedding_error": ("The text-embedding model could not be loaded. It downloads once on first use, so check your "
                        "internet connection, or run `python scripts/ingest_docs.py`.",),
    "embedding_model_mismatch": ("The study-document index was built with a different embedding model. Rebuild it with "
                                 "`python scripts/ingest_docs.py --reset`.",),
    "model_not_trained": ("The prediction models are missing. Train them with `python scripts/train_oulad_model.py`.",),
    "chroma_error": ("The study-document database could not be read. Try `python scripts/ingest_docs.py --reset`.",),
    "tool_exception": ("A tool stopped unexpectedly. Please try again; details are in the terminal log.",),
    "neo4j_error": ("The knowledge graph reported an error. Please try again; details are in the terminal log.",),
}


# ----------------------------------------------------------------------------- session state
def init_state(ss: MutableMapping[str, Any]) -> None:
    """Create missing session keys; never overwrites existing ones (safe on every rerun)."""
    defaults: dict[str, Any] = {"messages": [], "agent": None, "startup_error": None, "pending_input": None,
                                "busy": False, "services": None}
    for key, value in defaults.items():
        if key not in ss:
            ss[key] = value


def build_agent() -> tuple[AdvisorAgent | None, str | None]:
    """Create the agent; on failure return a student-friendly startup message (no secrets)."""
    try:
        return AdvisorAgent(), None
    except AgentConfigError as exc:               # these messages never contain key values
        return None, f"The advisor cannot start. {exc} Restart the app after changing `.env`."
    except Exception:
        logger.exception("agent start-up failed")
        return None, "The advisor could not start because of an unexpected problem. Check the terminal log for details."


_PREWARM_LOCK = threading.Lock()
_PREWARM = {"started": False, "result": None}


def prewarm_resources(agent: Any) -> bool:
    """Once per server process, in a background thread: load the prediction models, connect to Neo4j, load the embedding
    model and let the language model process its constant prompt. Everything here is shared by all sessions and only
    read afterwards, and nothing is stored per user, so sessions stay isolated. A failure is recorded, never raised: the
    real request then reports it in the normal way. Returns True if this call started the warm-up."""
    with _PREWARM_LOCK:
        if _PREWARM["started"]:
            return False
        _PREWARM["started"] = True

    def work() -> None:
        steps: dict[str, Any] = {}
        t0 = time.time()
        for name, fn in (("ml_models", _warm_ml), ("neo4j", _warm_neo4j), ("embedding_model", _warm_embedder),
                         ("language_model", lambda: agent.warm_up())):
            t = time.time()
            try:
                fn()
                steps[name] = {"ok": True, "seconds": round(time.time() - t, 1)}
            except Exception as exc:
                steps[name] = {"ok": False, "seconds": round(time.time() - t, 1), "error": type(exc).__name__}
        _PREWARM["result"] = {"seconds": round(time.time() - t0, 1), "steps": steps}
        logger.info("prewarm finished: %s", _PREWARM["result"])

    threading.Thread(target=work, name="prewarm", daemon=True).start()
    return True


def _warm_ml() -> None:
    from src.tools import oulad_ml_tool
    for scenario in ("early", "midterm"):
        path = oulad_ml_tool.model_path(scenario)
        if path.exists():
            oulad_ml_tool.load_model(path)


def _warm_neo4j() -> None:
    from src.tools import graph_tool
    graph_tool.get_driver(graph_tool.Neo4jSettings.from_config())


def _warm_embedder() -> None:
    from src.tools import rag_tool
    rag_tool.default_embedder()(["warm up"])


def ensure_agent(ss: MutableMapping[str, Any], prewarm: bool = False) -> Any:
    """The session's agent (created once; one conversation per browser session). `prewarm=True` (the app) also starts
    the shared, once-per-process resource warm-up."""
    if ss.get("agent") is None and not ss.get("startup_error"):
        ss["agent"], ss["startup_error"] = build_agent()
        if prewarm and ss["agent"] is not None:
            prewarm_resources(ss["agent"])
    return ss.get("agent")


def awaiting_clarification(ss: MutableMapping[str, Any]) -> bool:
    agent = ss.get("agent")
    return bool(agent is not None and getattr(agent, "awaiting_clarification", False))


# ----------------------------------------------------------------------------- submitting
def clean_input(text: Any) -> str:
    return " ".join(text.split())[:MAX_INPUT_CHARS] if isinstance(text, str) else ""


def queue_user_message(ss: MutableMapping[str, Any], text: Any) -> bool:
    """Record a student's message and mark it for processing. Returns False (and does nothing)
    for empty input or while another message is still being processed, so a double submit,
    a double click or a click on an example during a run cannot send the request twice."""
    cleaned = clean_input(text)
    if not cleaned or ss.get("pending_input") or ss.get("busy"):
        return False
    ss["messages"].append({"role": "user", "content": cleaned, "kind": "user", "trace": None, "issues": []})
    ss["pending_input"] = cleaned
    return True


def process_pending(ss: MutableMapping[str, Any]) -> dict[str, Any] | None:
    """Run the agent once for the queued message and append its reply. The reply is stored before
    returning, so a Streamlit rerun cannot lose a completed answer. Clarification answers need
    nothing special: `agent.ask` resumes the pending request by itself."""
    text = ss.get("pending_input")
    if not text or ss.get("busy"):
        return None
    ss["busy"] = True
    try:
        agent = ss.get("agent")
        if agent is None:
            msg = error_message(ss.get("startup_error") or GENERIC_ERROR)
        else:
            try:
                result = agent.ask(text)
            except Exception:                         # never show the exception text or a stack trace
                logger.exception("agent.ask failed")
                msg = error_message(GENERIC_ERROR)
            else:
                msg = message_from_result(result, getattr(agent, "max_iterations", agent_state.MAX_ITERATIONS))
        ss["messages"].append(msg)
        return msg
    finally:
        ss["pending_input"] = None
        ss["busy"] = False


def new_conversation(ss: MutableMapping[str, Any]) -> None:
    """Start over: forget the transcript, any pending clarification and the agent's history."""
    agent = ss.get("agent")
    if agent is not None:
        try:
            agent.reset()
        except Exception:
            logger.exception("agent reset failed")
    ss["messages"] = []
    ss["pending_input"] = None
    ss["busy"] = False


def error_message(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text, "kind": "error", "trace": None, "issues": []}


# ----------------------------------------------------------------------------- presenting results
def error_code(error: str | None) -> str:
    return (error or "").split(":", 1)[0].strip()


def friendly_issues(tool_results: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Fixable infrastructure problems behind failed tool calls, in plain language (deduplicated)."""
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for rec in tool_results:
        res = rec["result"]
        code = error_code(res["error"]) if res["status"] == "error" else ""
        if code in FRIENDLY and (rec["tool"], code) not in seen:
            seen.add((rec["tool"], code))
            out.append({"tool": TOOL_LABELS.get(rec["tool"], rec["tool"]), "code": code, "message": FRIENDLY[code][0]})
    return out


def _ollama_error_hint(kind: str, text: str) -> str:
    """Hints for a local Ollama failure; '' when the error is not recognisable (generic hints then apply)."""
    if any(k in text for k in ("requires more system memory", "out of memory", "insufficient memory", "model runner has unexpectedly stopped")):
        return ("The model needs more memory than is free. Close other programs or stop other containers "
                "(`docker compose stop`), lower OLLAMA_NUM_CTX in `.env`, and try again.")
    if ("not found" in text and "pull" in text) or "try pulling" in text:
        return llm_cfg.ollama_pull_help(config.OLLAMA_MODEL) + " Then try again."
    if any(k in text for k in ("readtimeout", "timed out", "timeout")) or "Timeout" in kind:
        return ("Ollama took too long to answer (CPU inference is slow, especially the first request while the model "
                "loads). Try again, or raise OLLAMA_TIMEOUT in `.env`.")
    if any(k in text for k in ("connecterror", "connection refused", "connect call failed", "all connection attempts failed",
                               "failed to connect", "getaddrinfo", "name or service not known", "10061", "10060", "11001",
                               "actively refused")) or "Connect" in kind:
        return f"Ollama could not be reached at {config.OLLAMA_BASE_URL}. " + llm_cfg.OLLAMA_START_HELP
    return ""


def llm_error_hint(log: list[dict[str, Any]]) -> str:
    """Actionable hint for a failed language-model call. The text is only classified (exception type and
    well-known provider error codes), never shown, so no provider message can leak to the student."""
    entry = next((e for e in reversed(log) if e.get("action") == "decide" and e.get("status") == "error"), None)
    kind = error_code(entry.get("error")) if entry else ""
    text = str((entry or {}).get("error") or "").lower()
    key_var = llm_cfg.key_env_name()
    if llm_cfg.active_provider() == "ollama":
        hint = _ollama_error_hint(kind, text)
        if hint:
            return hint
    if any(k in kind for k in ("Authentication", "PermissionDenied")) or any(
            k in text for k in ("api key not valid", "api_key_invalid", "unauthenticated", "permission_denied")):
        return f"The language model rejected the API key. Check {key_var} in `.env` and restart the app."
    if "RateLimit" in kind or any(k in text for k in ("resource_exhausted", "quota", "429")):
        return "The language model is rate-limiting requests (or the quota is used up). Wait a minute and try again."
    if "Overloaded" in kind or any(k in text for k in ("high demand", "overloaded", "503", "unavailable")):
        return ("The language model is temporarily overloaded (HTTP 503). This is on the provider's side, not a "
                "problem with your key or network. Wait a minute and try again, or set a different LLM_MODEL in `.env` "
                "and restart the app.")
    if any(k in kind for k in ("Connection", "Timeout")) or "deadline" in text:
        return "The language-model API could not be reached. Check your internet connection and try again."
    if "NotFound" in kind or any(k in text for k in ("not found", "not_found")):
        return "The configured model was not found. Check LLM_MODEL and LLM_PROVIDER in `.env`."
    return "The language model call failed. Try again; if it keeps happening, check the terminal log."


def _tool_input(tool: str, args: dict[str, Any]) -> str:
    if tool == RAG_TOOL:
        return str(args.get("query", ""))
    if tool == GRAPH_TOOL:
        return f"{args.get('query_type', '')}: {args.get('name', '') or ''}".strip(": ")
    return " ".join(str(args[k]) for k in ("code_module", "code_presentation", "scenario") if args.get(k))


def graph_relationships(results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for rec in results:
        if rec["tool"] != GRAPH_TOOL or rec["result"]["status"] != "ok":
            continue
        d = rec["result"]["data"] or {}
        topic = (d.get("topic") or {}).get("name", "")
        if d.get("topic_found") and d.get("n_results") == 0 and d.get("topic_note"):
            lines.append(str(d["topic_note"]))                # the topic exists; no relationships were returned
        for r in d.get("prerequisites", []):
            lines.append(f"{' -> '.join(r['path'])}   (prerequisite, distance {r['distance']})")
        for r in d.get("dependents", []):
            lines.append(f"{' -> '.join(r['path'])}   (dependent, distance {r['distance']})")
        for r in d.get("related", []):
            lines.append(f"{topic} -- {r['name']}   ({r['relationship']})")
        for r in d.get("resources", []):
            lines.append(f"{topic} -> {r['name']}   (RECOMMENDS, rank {r['rank']}, {r['type']}, {r['level']})")
        sc = d.get("scope")
        for r in d.get("topics", []):
            lines.append(f"{sc['name']} -> {r['name']}   ({r['subject']}, difficulty {r['difficulty']})")
        for r in d.get("results", []):
            lines.append(f"{r['label']}: {r['name']}")
    return lines[:20]


def build_trace(result: AgentResult, max_iterations: int) -> dict[str, Any]:
    """Compact, student-safe summary of one run: tools and statuses, sources, graph relationships,
    prediction. No model reasoning, no raw prompts, no secrets."""
    state = result.state or {}
    results = state.get("tool_results", [])
    tools, sources, seen = [], [], set()
    for rec in results:
        res = rec["result"]
        tools.append({"iteration": rec["iteration"], "tool": TOOL_LABELS.get(rec["tool"], rec["tool"]),
                      "input": _tool_input(rec["tool"], rec["args"]), "status": res["status"],
                      "error": error_code(res["error"]) or None})
        if rec["tool"] == RAG_TOOL and res["status"] == "ok":
            for r in res["data"].get("results", []):
                if r["chunk_id"] not in seen:
                    seen.add(r["chunk_id"])
                    sources.append({k: r.get(k) for k in ("source", "page", "title", "chunk_id", "similarity")})
    prediction = None
    for rec in results:
        if rec["tool"] == ML_TOOL and rec["result"]["status"] == "ok":
            d = rec["result"]["data"]
            prediction = {"scenario": d["scenario"], "day": d["prediction_day"],
                          "value": d["predicted_future_assessment_performance"],
                          "confidence_note": d.get("confidence_note", ""), "warnings": d.get("warnings", [])}
    used_ok = {rec["tool"] for rec in results if rec["result"]["status"] == "ok"}
    steps = [f"#{e['iteration']} {e['action']}" + (f" {e['tool']}" if e.get("tool") else "") + f" [{e['status']}]"
             for e in result.log]
    return {"decisions": result.iterations, "max_decisions": max_iterations, "status": result.status,
            "tools": tools, "sources": sources, "graph": graph_relationships(results), "prediction": prediction,
            "sample_content": bool(used_ok & {RAG_TOOL, GRAPH_TOOL}), "steps": steps}


def message_from_result(result: AgentResult, max_iterations: int) -> dict[str, Any]:
    state = result.state or {}
    issues = friendly_issues(state.get("tool_results", []))
    if result.status == agent_state.ERROR:
        return {"role": "assistant", "kind": "error", "content": result.response,
                "trace": None, "issues": [{"tool": "Language model", "code": "llm_error",
                                           "message": llm_error_hint(result.log)}]}
    kind = "clarification" if result.status == agent_state.NEEDS_CLARIFICATION else "answer"
    return {"role": "assistant", "kind": kind, "content": result.response,
            "trace": build_trace(result, max_iterations), "issues": issues}


def safe_markdown(text: str) -> str:
    """Stop `$...$` in model text from being typeset as math."""
    return text.replace("$", "\\$")


# ----------------------------------------------------------------------------- service check
def service_status() -> dict[str, dict[str, Any]]:
    """What is ready and what to fix. Reports presence of settings, never their values."""
    out: dict[str, dict[str, Any]] = {}
    prov = llm_cfg.active_provider()
    if prov not in llm_cfg.SUPPORTED_PROVIDERS:
        out["Language model"] = {"ok": False, "detail": "LLM_PROVIDER is not supported",
                                 "fix": "Set LLM_PROVIDER=ollama (local), anthropic or gemini in `.env` and restart."}
    elif prov == "ollama":
        out["Language model"] = llm_cfg.check_ollama()           # local HTTP check, no model call
    else:
        has_key = bool(llm_cfg.configured_key(prov).strip())
        out["Language model"] = {
            "ok": has_key, "detail": f"{prov} model {config.LLM_MODEL}" if has_key else f"no {llm_cfg.key_env_name(prov)} configured",
            "fix": "" if has_key else llm_cfg.missing_key_message(prov) + " Restart the app afterwards."}
    models = [Path(config.MODEL_DIR) / f"oulad_{s}.joblib" for s in ("early", "midterm")]
    present = all(p.exists() for p in models)
    out["Prediction models"] = {"ok": present, "detail": "early and midterm models found" if present else "model files missing",
                                "fix": "" if present else "Run `python scripts/train_oulad_model.py`."}
    stats = rag_tool.get_collection_stats()
    if stats["status"] == "ok":
        out["Study documents (ChromaDB)"] = {"ok": True, "fix": "",
                                             "detail": f"{stats['data']['n_documents']} documents, {stats['data']['n_chunks']} passages"}
    else:
        out["Study documents (ChromaDB)"] = {"ok": False, "detail": error_code(stats["error"]),
                                             "fix": FRIENDLY.get(error_code(stats["error"]), ("Run `python scripts/ingest_docs.py`.",))[0]}
    conn = graph_tool.check_connection()
    if conn["status"] != "ok":
        code = error_code(conn["error"])
        out["Knowledge graph (Neo4j)"] = {"ok": False, "detail": code,
                                          "fix": FRIENDLY.get(code, ("Start Neo4j with `docker compose up -d`.",))[0]}
    else:
        schema = graph_tool.get_graph_schema()
        if schema["status"] == "ok":
            out["Knowledge graph (Neo4j)"] = {"ok": True, "fix": "", "detail": f"{schema['data']['total_nodes']} nodes, "
                                                                              f"{schema['data']['total_relationships']} relationships"}
        else:
            out["Knowledge graph (Neo4j)"] = {"ok": False, "detail": "connected, but the graph is empty",
                                              "fix": FRIENDLY["graph_not_initialized"][0]}
    return out
