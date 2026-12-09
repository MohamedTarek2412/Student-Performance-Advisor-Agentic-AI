"""Deterministic grounding of the final response.

The model writes the explanation; this module appends two sections built ONLY from the actual
tool results, so they cannot be invented or forgotten by the model:

  Evidence (from tools)  retrieved sources, graph relationships, the prediction value
  Notes                  mandatory caveats (prediction scope, sample content), tool failures,
                         grounding warnings, and, when the decision limit was hit, what is unresolved

Grounding checks (no extra model call): the model's own wording is never treated as evidence. A note
says so, flags a predicted value or a document name in the wording that no successful tool result
contains, and says plainly when no tool result backs the answer at all.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage

from src.agent.state import AgentState, message_text
from src.agent.tools import GRAPH_TOOL, ML_TOOL, RAG_TOOL

PREDICTION_SCOPE = ("This is an estimate of Future Assessment Performance (the weighted mean of future TMA/CMA "
                    "scores, 0-100), not a final course grade, and it does not predict withdrawal or dropout.")
SAMPLE_GRAPH = "The knowledge graph is sample demonstration content, not an authoritative curriculum."
SAMPLE_DOCS = "The knowledge-base documents are sample demonstration content, not authoritative academic sources."
MAX_EVIDENCE = 8
NO_EVIDENCE = ("No tool returned a usable result, so nothing in this answer is backed by tool evidence; "
               "treat it as general information only.")
WORDING_NOTE = ("Only the Evidence section comes directly from tool results; the rest of the answer is the "
                "assistant's own wording, and any general advice in it is not a retrieved finding.")
TOPIC_RELATION_QUERIES = ("prerequisites", "dependents", "related", "resources")
_DENIES_TOPIC = re.compile(r"(does not exist|doesn't exist|do not exist|not found|no topic (?:named|called)|"
                           r"is not in the (?:knowledge )?graph|cannot be found|could not find|couldn't find|"
                           r"is missing from the (?:knowledge )?graph)", re.IGNORECASE)
_OUT_OF_100 = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:/|out of)\s*100\b", re.IGNORECASE)
_DOC_NAME = re.compile(r"\b([A-Za-z0-9_\-]+\.(?:md|txt|pdf))\b", re.IGNORECASE)


def _ok(rec: dict[str, Any]) -> bool:
    return rec["result"]["status"] == "ok"


def _supports(rec: dict[str, Any]) -> bool:
    """A successful call that actually yields evidence: a document search that found nothing relevant does not."""
    if not _ok(rec):
        return False
    if rec["tool"] == RAG_TOOL:
        return bool((rec["result"]["data"] or {}).get("sufficient", True))
    return True


def _snippet(text: str, limit: int = 220) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _topic_confirmation(rec: dict[str, Any]) -> str | None:
    """'The graph confirmed that the topic exists': stated apart from the relationships, so an empty list is never read as
    a missing topic. Only a result that carries a resolved topic (data.topic) can say it."""
    d = rec["result"]["data"] or {}
    topic = d.get("topic")
    if rec["args"].get("query_type") not in TOPIC_RELATION_QUERIES or not isinstance(topic, dict) or not topic.get("name"):
        return None
    extra = ", ".join(str(x) for x in (topic.get("subject"), f"difficulty {topic['difficulty']}" if topic.get("difficulty") is not None else None) if x)
    return f'Graph confirmed that the topic "{topic["name"]}" exists' + (f" ({extra})." if extra else ".")


def _graph_line(rec: dict[str, Any]) -> str | None:
    d = rec["result"]["data"] or {}
    qt = rec["args"].get("query_type")
    topic = (d.get("topic") or {}).get("name") or rec["args"].get("name")
    if qt == "prerequisites":
        rows = d.get("prerequisites", [])
        body = "; ".join(f"{r['name']} (distance {r['distance']}, path: {' -> '.join(r['path'])})" for r in rows[:5])
        return f"Graph, prerequisites of {topic}: " + (body or "No prerequisite relationships were returned within depth %s." % d.get("max_depth"))
    if qt == "dependents":
        rows = d.get("dependents", [])
        body = "; ".join(f"{r['name']} (distance {r['distance']})" for r in rows[:6])
        return f"Graph, topics that depend on {topic}: " + (body or "No dependent topics were returned within depth %s." % d.get("max_depth"))
    if qt == "related":
        rows = d.get("related", [])
        body = "; ".join(f"{r['name']} [{r['relationship']}]" for r in rows[:6])
        return f"Graph, topics related to {topic}: " + (body or "No related topics were returned.")
    if qt == "resources":
        rows = d.get("resources", [])
        body = "; ".join(f"{r['name']} ({r['type']}, {r['level']}, rank {r['rank']})" for r in rows[:5])
        return f"Graph, resources recommended for {topic}: " + (body or "No learning resources were returned.")
    if qt == "topics_covered":
        sc = d.get("scope", {})
        names = ", ".join(t["name"] for t in d.get("topics", [])[:8])
        line = f"Graph, {sc.get('type', 'scope')} {sc.get('name')} covers {d.get('n_results', 0)} topics: {names}"
        edges = "; ".join(f"{e['topic']} requires {', '.join(e['requires'])}" for e in d.get("prerequisite_edges", [])[:12])
        return line + (f". Direct prerequisites among them: {edges}" if edges else "")
    if qt == "search":
        body = "; ".join(f"{r['label']}: {r['name']}" for r in d.get("results", [])[:6])
        return f"Graph search '{d.get('query')}': " + (body or "no matches")
    if qt == "schema":
        return f"Graph schema: {d.get('total_nodes')} nodes, {d.get('total_relationships')} relationships"
    return None


def evidence_lines(results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for rec in results:
        if not _ok(rec):
            continue
        d = rec["result"]["data"] or {}
        if rec["tool"] == RAG_TOOL:
            for r in d.get("results", []):
                cid = r.get("chunk_id")
                if cid in seen or len(seen) >= MAX_EVIDENCE:
                    continue
                seen.add(cid)
                page = f", page {r['page']}" if r.get("page") is not None else ""
                title = f" - {r['title']}" if r.get("title") else ""
                lines.append(f"Document: {r['source']}{page}{title} (passage {cid}, similarity {r['similarity']}): "
                             f"\"{_snippet(r.get('text'))}\"")
        elif rec["tool"] == GRAPH_TOOL:
            confirmed = _topic_confirmation(rec)
            if confirmed and confirmed not in lines:        # say it once per topic, however many queries asked
                lines.append(confirmed)
            line = _graph_line(rec)
            if line:
                lines.append(line)
        elif rec["tool"] == ML_TOOL:
            lines.append(f"Prediction ({d['scenario']} scenario, day {d['prediction_day']}): "
                         f"{d['predicted_future_assessment_performance']} / 100 - an estimate, not an actual result")
            used = ", ".join(f"{k}={v}" for k, v in (d.get("inputs_used") or {}).items())
            lines.append(f"Prediction inputs actually used: {used}")
    return lines


def unsupported_claims(answer: str, state: AgentState) -> list[str]:
    """Warnings for specifics in the model's wording that no successful tool result (or student message) contains."""
    results = [r for r in state.get("tool_results", []) if _ok(r)]
    student = " ".join(message_text(m.content) for m in state.get("messages", [])
                       if isinstance(m, HumanMessage) and not m.additional_kwargs.get("agent_note"))
    out: list[str] = []
    predicted = [r["result"]["data"]["predicted_future_assessment_performance"] for r in results if r["tool"] == ML_TOOL]
    said_by_student = {float(x) for x in _OUT_OF_100.findall(student)}
    for raw in dict.fromkeys(_OUT_OF_100.findall(answer)):
        value = float(raw)
        if value in said_by_student or any(abs(value - p) < 0.06 for p in predicted):
            continue
        out.append(f"The wording mentions a score of {raw} out of 100 that no prediction result contains; "
                   "rely only on the Evidence section for predicted values.")
    confirmed = {str((r["result"]["data"] or {}).get("topic", {}).get("name") or "") for r in results
                 if r["tool"] == GRAPH_TOOL and isinstance((r["result"]["data"] or {}).get("topic"), dict)}
    for name in sorted(n for n in confirmed if n):
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer):
            if name.lower() in sentence.lower() and _DENIES_TOPIC.search(sentence):
                out.append(f'The wording says the topic "{name}" does not exist, but the graph confirmed that it exists; an '
                           "empty list only means that no relationships were returned.")
                break
    sources = {str(x.get("source", "")).lower() for r in results if r["tool"] == RAG_TOOL
               for x in (r["result"]["data"] or {}).get("results", [])}
    for name in dict.fromkeys(_DOC_NAME.findall(answer)):
        if name.lower() not in sources:
            out.append("The wording names a document that no search returned; it is not a verified source "
                       "(only the documents listed under Evidence were retrieved).")
    return out


def note_lines(state: AgentState, limit_reached: bool, answer: str = "") -> list[str]:
    results = state.get("tool_results", [])
    notes: list[str] = []
    ml_ok = [r for r in results if r["tool"] == ML_TOOL and _ok(r)]
    if ml_ok:
        d = ml_ok[-1]["result"]["data"]
        notes.append(PREDICTION_SCOPE)
        notes.append(d.get("confidence_note", ""))
        notes += [f"Warning: {w}" for w in d.get("warnings", [])]
        if d.get("imputed_fields"):
            notes.append("Not provided, so filled by the model's preprocessing with typical training values: "
                         + ", ".join(d["imputed_fields"]) + ". Required fields are never defaulted.")
    if any(r["tool"] == GRAPH_TOOL and _ok(r) for r in results):
        notes.append(SAMPLE_GRAPH)
    if any(r["tool"] == RAG_TOOL and _supports(r) for r in results):
        notes.append(SAMPLE_DOCS)
    for r in results:
        if r["tool"] == RAG_TOOL and _ok(r) and not _supports(r):
            d = r["result"]["data"] or {}
            notes.append(f"Document search found no passage relevant enough (best similarity {d.get('best_similarity')}, "
                         f"threshold {d.get('min_similarity')}): the knowledge base does not appear to contain information "
                         "on this question, and the passages that were retrieved are not used as evidence.")
    for idx, r in enumerate(results):
        if not _ok(r):
            label = {ML_TOOL: "Prediction", RAG_TOOL: "Document search", GRAPH_TOOL: "Knowledge-graph query"}.get(r["tool"], r["tool"])
            retried = any(_ok(later) and later["tool"] == r["tool"] for later in results[idx + 1:])
            tail = "a later call to the same tool succeeded." if retried else "no result from it was used."
            notes.append(f"{label} failed ({r['result']['error']}); {tail}")
    if results and not any(_supports(r) for r in results):
        notes.append(NO_EVIDENCE)
    elif results:
        notes.append(WORDING_NOTE)
    notes += unsupported_claims(answer, state) if answer else []
    if limit_reached:
        n = state.get("max_iterations")
        notes.append(f"The limit of {n} agent decisions was reached, so this answer may be incomplete.")
        if state.get("clarification"):
            notes.append(f"Unresolved: the agent was still waiting for an answer to: \"{state['clarification']}\"")
    return [n for n in notes if n]


def assemble_final(answer: str, state: AgentState, limit_reached: bool = False) -> str:
    body = answer.strip() or "I could not produce a written summary; the tool results are listed below."
    parts = [body]
    ev = evidence_lines(state.get("tool_results", []))
    if ev:
        parts.append("Evidence (from tools):\n" + "\n".join(f"- {line}" for line in ev))
    notes = note_lines(state, limit_reached, answer)
    if notes:
        parts.append("Notes:\n" + "\n".join(f"- {n}" for n in notes))
    return "\n\n".join(parts)
