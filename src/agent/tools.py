"""Adapters that expose the three existing tools to the agent.

Each adapter is a thin wrapper: it validates the LLM's arguments, calls the existing tool
UNCHANGED and returns its `{status, data, error}` envelope untouched. Nothing is reimplemented.

  predict_student_performance -> src.tools.oulad_ml_tool.predict_future_assessment
  search_knowledge_base       -> src.tools.rag_tool.search_knowledge_base
  query_knowledge_graph       -> src.tools.graph_tool (7 predefined query types, never raw Cypher)
  ask_user                    -> handled by the graph itself (clarification), not a data tool
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.schemas import ToolResult, error
from src.tools import graph_tool, oulad_ml_tool, rag_tool

ML_TOOL = "predict_student_performance"
RAG_TOOL = "search_knowledge_base"
GRAPH_TOOL = "query_knowledge_graph"
ASK_TOOL = "ask_user"
DATA_TOOLS = (ML_TOOL, RAG_TOOL, GRAPH_TOOL)
TOPIC_QUERIES = ("prerequisites", "dependents", "related", "resources")   # query types whose `name` must be a topic
GRAPH_QUERY_TYPES = ("prerequisites", "dependents", "related", "resources", "topics_covered", "search", "schema")
# One valid call per tool, shown to the model inside validation errors so a failed call can be corrected.
VALID_EXAMPLES: dict[str, dict[str, Any]] = {
    ML_TOOL: {"code_module": "BBB", "code_presentation": "2014J"},
    RAG_TOOL: {"query": "time management tips"},
    GRAPH_TOOL: {"query_type": "prerequisites", "name": "Machine Learning Concepts"},
}


# ----------------------------------------------------------------------------- argument schemas
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictArgs(_Strict):
    code_module: str | None = Field(None, description="Module code, e.g. 'BBB'. Required.")
    code_presentation: str | None = Field(None, description="Presentation like '2014J' or '2014B'. Required.")
    scenario: Literal["early", "midterm"] | None = Field(
        None, description="Omit to auto-select: midterm if n_submitted and score_mean are given, else early.")
    n_submitted: float | None = Field(None, description="Midterm: number of TMA/CMA assignments scored so far.")
    score_mean: float | None = Field(None, description="Midterm: mean score (0-100) of those assignments.")
    n_due: float | None = Field(None, description="Midterm, optional: assignments due so far.")
    score_last: float | None = Field(None, description="Midterm, optional: most recent score.")
    score_min: float | None = Field(None, description="Midterm, optional: lowest score so far.")
    clicks_total: float | None = Field(None, description="Midterm, optional: course-site clicks up to day 100.")
    active_days: float | None = Field(None, description="Midterm, optional: days with site activity up to day 100.")
    clicks_prestart: float | None = Field(None, description="Optional: course-site clicks before the module started.")
    studied_credits: float | None = Field(None, description="Optional: credits studied.")
    num_of_prev_attempts: float | None = Field(None, description="Optional: previous attempts at this module.")
    date_registration: float | None = Field(None, description="Optional: registration day relative to start (negative = before).")
    highest_education: str | None = Field(None, description="Optional, e.g. 'A Level or Equivalent'.")
    age_band: str | None = Field(None, description="Optional: '0-35', '35-55' or '55<='.")
    imd_band: str | None = Field(None, description="Optional deprivation band, e.g. '20-30%'.")
    gender: str | None = Field(None, description="Optional: 'M' or 'F'.")
    region: str | None = Field(None, description="Optional region name.")
    disability: str | None = Field(None, description="Optional: 'Y' or 'N'.")


class SearchArgs(_Strict):
    query: str = Field(..., description="REQUIRED. What to look for in the study-advice documents, e.g. 'time management tips'.")
    top_k: int = Field(4, ge=1, le=10, description="Number of passages to retrieve.")


class GraphArgs(_Strict):
    query_type: Literal[GRAPH_QUERY_TYPES] = Field(  # type: ignore[valid-type]
        ..., description="REQUIRED. Exactly one of: prerequisites (topics to learn BEFORE `name`), dependents (topics "
        "that need `name`), related (related topics), resources (learning resources for a topic), topics_covered "
        "(topics in a subject or course, plus the direct prerequisite relationships among them), search (keyword search), schema (describe the graph).")
    name: str | None = Field(None, description="REQUIRED for every query_type except schema: topic name "
                             "(prerequisites/dependents/related/resources), subject or course name (topics_covered), "
                             "or search text (search).")
    max_depth: int = Field(3, ge=1, le=6, description="Prerequisite/dependent traversal depth.")
    level: str | None = Field(None, description="resources: filter 'beginner', 'intermediate' or 'advanced'.")
    resource_type: str | None = Field(None, description="resources: 'tutorial', 'reading', 'exercise' or 'project'.")
    limit: int = Field(10, ge=1, le=50)
    include_same_subject: bool = Field(False, description="related: also list topics from the same subject.")
    node_types: list[str] | None = Field(None, description="search only, optional: restrict to Course, Subject, Topic, "
                                         "Skill, LearningResource. NOT the query type.")


class AskArgs(_Strict):
    question: str = Field(..., description="REQUIRED. One focused question for the student about the missing information.")


# ----------------------------------------------------------------------------- registry
@dataclass
class ToolConfig:
    """Where the existing tools find their data. All None = project defaults; tests inject isolated ones."""
    model_dir: Path | str | None = None
    chroma_path: Path | str | None = None
    collection: str | None = None
    embedder: Any = None
    graph_namespace: str | None = None
    neo4j_settings: Any = None


@dataclass
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    func: Callable[[dict[str, Any]], ToolResult] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_langchain_tool(self) -> StructuredTool:
        return StructuredTool.from_function(func=lambda **kw: "", name=self.name,
                                            description=self.description, args_schema=self.args_schema)


def build_tools(cfg: ToolConfig | None = None) -> dict[str, ToolSpec]:
    cfg = cfg or ToolConfig()

    def ml(args: dict[str, Any]) -> ToolResult:
        scenario = args.pop("scenario", None)
        return oulad_ml_tool.predict_future_assessment(args, scenario=scenario, model_dir=cfg.model_dir)

    def rag(args: dict[str, Any]) -> ToolResult:
        return rag_tool.search_knowledge_base(args["query"], top_k=args.get("top_k", 4), collection_name=cfg.collection,
                                              chroma_path=cfg.chroma_path, embedder=cfg.embedder)

    def graph(args: dict[str, Any]) -> ToolResult:
        res = graph_query(args)
        q, name = args["query_type"], args.get("name")
        if (name and q in TOPIC_QUERIES and res["status"] == "error"
                and str(res["error"]).startswith("topic_not_found")):
            # A subject or course is not a topic: tell the model which query type fits instead of a bare "not found".
            kw = {"namespace": cfg.graph_namespace, "settings": cfg.neo4j_settings}
            probe = graph_tool.find_topics_covered(name, limit=50, **kw)
            if probe["status"] == "ok":
                scope = probe["data"].get("scope", {})
                return error(f"wrong_query_type: {scope.get('name', name)!r} is a {scope.get('type', 'subject or course')}, "
                             f"not a topic, so '{q}' does not apply to it; use query_type 'topics_covered' to list the "
                             "topics it covers, then query individual topics",
                             {"valid_example": {"query_type": "topics_covered", "name": scope.get("name", name)},
                              "scope": scope})
        if (name and q == "topics_covered" and res["status"] == "error"
                and str(res["error"]).startswith("scope_not_found")):
            # The mirror case: `topics_covered` is for subjects and courses. A TOPIC name fails there, but the topic EXISTS.
            kw = {"namespace": cfg.graph_namespace, "settings": cfg.neo4j_settings}
            probe = graph_tool.find_prerequisites(name, max_depth=1, **kw)
            if probe["status"] == "ok":
                topic = (probe["data"] or {}).get("topic") or {}
                return error(f"wrong_query_type: {topic.get('name', name)!r} is a topic (it exists in the graph), not a "
                             "subject or course, so 'topics_covered' does not apply to it; use query_type 'prerequisites', "
                             "'dependents', 'related' or 'resources' for a topic",
                             {"valid_example": {"query_type": "prerequisites", "name": topic.get("name", name)},
                              "topic": topic, "topic_found": True})
        if q == "topics_covered" and name and res["status"] == "ok":
            res = with_prerequisite_edges(res, {"namespace": cfg.graph_namespace, "settings": cfg.neo4j_settings})
        return res

    def graph_query(args: dict[str, Any]) -> ToolResult:
        kw = {"namespace": cfg.graph_namespace, "settings": cfg.neo4j_settings}
        q, name = args["query_type"], args.get("name")
        if q == "schema":
            return graph_tool.get_graph_schema(**kw)
        if not name:
            return error(f"invalid_arguments: 'name' is required for query_type '{q}'",
                         {"missing": ["name"], "invalid": [], "unknown": [],
                          "valid_example": {"query_type": q, "name": "Machine Learning Concepts"}})
        if q == "prerequisites":
            return graph_tool.find_prerequisites(name, max_depth=args["max_depth"], **kw)
        if q == "dependents":
            return graph_tool.find_dependent_topics(name, max_depth=args["max_depth"], **kw)
        if q == "related":
            return graph_tool.find_related_topics(name, limit=args["limit"],
                                                  include_same_subject=args["include_same_subject"], **kw)
        if q == "resources":
            return graph_tool.find_learning_resources(name, level=args.get("level"), resource_type=args.get("resource_type"),
                                                      limit=args["limit"], **kw)
        if q == "topics_covered":
            return graph_tool.find_topics_covered(name, limit=50, **kw)   # a whole course, not the generic default 10
        return graph_tool.search_graph(name, node_types=args.get("node_types"), limit=args["limit"], **kw)

    return {
        ML_TOOL: ToolSpec(ML_TOOL, "Estimate a student's Future Assessment Performance (0-100, weighted mean of future "
                          "TMA/CMA scores). Not a final grade; does not predict withdrawal. REQUIRED: code_module and "
                          "code_presentation, both from the student; midterm also needs n_submitted and score_mean. "
                          'Example: {"code_module": "BBB", "code_presentation": "2014J"}', PredictArgs, ml),
        RAG_TOOL: ToolSpec(RAG_TOOL, "Semantic search over sample study-advice documents (study strategies, time "
                           "management, learning techniques). Returns passages with source file, page and similarity. "
                           'REQUIRED: query. Example: {"query": "time management tips"}', SearchArgs, rag),
        GRAPH_TOOL: ToolSpec(GRAPH_TOOL, "Query the sample educational knowledge graph: prerequisites, dependents, "
                             "related topics, learning resources, topics of a course or subject, keyword search. "
                             "REQUIRED: query_type (one of " + ", ".join(GRAPH_QUERY_TYPES) + ") and name (except for "
                             'schema). Example: {"query_type": "prerequisites", "name": "Machine Learning Concepts"}',
                             GraphArgs, graph),
        ASK_TOOL: ToolSpec(ASK_TOOL, "Ask the student ONE focused question when REQUIRED information is missing (for a "
                           "prediction: the module code or the presentation). Never use it for details a tool does "
                           'not need. Example: {"question": "Which module and presentation are you in, e.g. BBB 2014J?"}',
                           AskArgs, None),
    }


# ----------------------------------------------------------------------------- execution
MAX_EDGE_TOPICS = 12


def with_prerequisite_edges(res: ToolResult, kw: dict[str, Any]) -> ToolResult:
    """Add the DIRECT prerequisite relationships among the topics of a subject/course to a `topics_covered` result, so
    a learning order can be read from the graph itself. Each edge comes from a real `find_prerequisites` call."""
    data = dict(res["data"] or {})
    rows = data.get("topics", [])
    ids = [t["id"] for t in rows if t.get("id")][:MAX_EDGE_TOPICS]
    complete = len(ids) == len(rows)
    r = graph_tool.find_direct_prerequisites(ids, **kw)            # ONE Cypher query for all topics (no N+1)
    if r["status"] == "ok":
        edges = (r["data"] or {}).get("edges", [])
    else:
        edges, complete = [], False
    data["prerequisite_edges"] = edges
    data["prerequisite_edges_complete"] = complete
    return {**res, "data": data}

# Arguments that must literally come from the student's own words (never invented by the model).
LITERAL_ML_ARGS = ("code_module", "code_presentation", "studied_credits", "num_of_prev_attempts", "date_registration")
# Numeric ml arguments that may be computed from numbers the student gave (a mean, a count, ...).
DERIVED_ML_ARGS = ("n_submitted", "n_due", "score_mean", "score_last", "score_min", "clicks_total", "active_days",
                   "clicks_prestart")
DEMOGRAPHIC_ARGS = {"gender", "region", "disability", "highest_education", "age_band", "imd_band"}


def ungrounded_ml_args(args: dict[str, Any], student_text: str) -> list[str]:
    """Names of ML arguments that cannot come from the student's messages (so they were invented)."""
    text = student_text.lower()
    bad: list[str] = []
    for name in LITERAL_ML_ARGS:
        v = args.get(name)
        if v is None:
            continue
        forms = {str(v).lower()}
        if isinstance(v, float) and v == int(v):
            forms.add(str(int(v)))
        if not any(re.search(rf"(?<![\w.]){re.escape(f)}(?![\w])", text) for f in forms):
            bad.append(name)
    if not re.search(r"\d", text):                      # numbers can only be derived from numbers
        bad += [n for n in DERIVED_ML_ARGS if args.get(n) is not None]
    return bad


def validation_error(name: str, raw_args: dict[str, Any], exc: ValidationError) -> ToolResult:
    """Structured `invalid_arguments` error: which fields are missing / invalid / unknown, a valid example call
    and, when the mistake is recognisable, a hint. The tool itself is never run for such a call."""
    missing: list[str] = []
    unknown: list[str] = []
    invalid: list[dict[str, str]] = []
    for e in exc.errors():
        field_name = ".".join(map(str, e["loc"])) or "arguments"
        if e["type"] == "missing":
            missing.append(field_name)
        elif e["type"] == "extra_forbidden":
            unknown.append(field_name)
        else:
            invalid.append({"field": field_name, "problem": e["msg"]})
    parts = []
    if missing:
        parts.append(f"missing required {missing}")
    if invalid:
        parts.append("invalid " + "; ".join(f"{i['field']}: {i['problem']}" for i in invalid[:5]))
    if unknown:
        parts.append(f"unknown fields {unknown}")
    data: dict[str, Any] = {"missing": missing, "invalid": invalid, "unknown": unknown,
                            "valid_example": VALID_EXAMPLES.get(name)}
    hint = None
    if name == GRAPH_TOOL and ("query_type" in missing or any(i["field"] == "query_type" for i in invalid)):
        shown = raw_args.get("query_type")
        guess = next((v for v in [shown, *(raw_args.get("node_types") or [])]
                      if isinstance(v, str) and v in GRAPH_QUERY_TYPES), None)
        hint = (f"Did you mean query_type='{guess}'? " if guess else "") + \
               f"query_type must be exactly one of {list(GRAPH_QUERY_TYPES)}"
    elif name == ML_TOOL and missing:
        hint = "code_module and code_presentation must come from the student; if they are unknown, call ask_user"
    if hint:
        data["hint"] = hint
    return error("invalid_arguments: " + "; ".join(parts or ["arguments could not be validated"]), data)


# Failure codes the model can act on. `CORRECTABLE`: a better call may succeed; `ASK`: only the student can help.
# Anything else (database down, topic not found, invalid_values, ...) is final and must be reported as it is.
CORRECTABLE_ERRORS = ("invalid_arguments", "wrong_query_type", "unknown_tool", "unknown_fields", "invalid_top_k", "invalid_max_depth",
                      "invalid_limit", "invalid_level", "invalid_resource_type", "invalid_node_types", "invalid_topic",
                      "empty_topic", "empty_query", "invalid_query", "invalid_include_same_subject")
ASK_ERRORS = ("missing_fields", "ungrounded_arguments")


def error_kind(result: ToolResult) -> str | None:
    """'correct' / 'ask' when a failed call can be retried or needs the student, else None."""
    if result.get("status") == "ok":
        return None
    code = str(result.get("error") or "").split(":", 1)[0].strip()
    if code in ASK_ERRORS:
        return "ask"
    return "correct" if code in CORRECTABLE_ERRORS else None


def run_tool(tools: dict[str, ToolSpec], name: str, raw_args: dict[str, Any], student_text: str = "") -> ToolResult:
    """Validate and execute one tool call. Never raises: every failure is a structured error."""
    spec = tools.get(name)
    if spec is None or spec.func is None or name not in DATA_TOOLS:
        return error(f"unknown_tool: '{name}' is not available; use one of {list(DATA_TOOLS)}")
    try:
        args = spec.args_schema.model_validate(raw_args or {}).model_dump(exclude_none=True)
    except ValidationError as exc:
        return validation_error(name, raw_args or {}, exc)
    if name == ML_TOOL:
        bad = ungrounded_ml_args(args, student_text)
        if bad:
            return error(f"ungrounded_arguments: {bad} are not in the student's messages; ask the student instead "
                         "of guessing values")
    try:
        return spec.func(args)
    except Exception as exc:                             # adapters never let a tool crash the agent
        return error(f"tool_exception: {type(exc).__name__}: {exc}")


# ----------------------------------------------------------------------------- views of results
def compact_for_llm(tool: str, result: ToolResult) -> str:
    """Structured JSON fed back to the LLM. Keeps status/error, sources, relationships and
    prediction caveats; drops only bulky duplicates."""
    view: dict[str, Any] = {"tool": tool, "status": result["status"], "error": result["error"]}
    data = result.get("data")
    if isinstance(data, dict):
        d = dict(data)
        if result["status"] != "ok":
            pass                                          # error details (valid_example, hint, ...) go to the model as they are
        elif tool == RAG_TOOL:
            d["results"] = [{k: r.get(k) for k in ("source", "page", "title", "chunk_id", "similarity", "text")}
                            for r in d.get("results", [])]
            d.pop("score_note", None)
        elif tool == GRAPH_TOOL:
            for key, val in list(d.items()):
                if isinstance(val, list) and val and isinstance(val[0], dict):
                    d[key] = [{k: v for k, v in row.items() if k != "description"} for row in val]
        elif tool == ML_TOOL:
            d.pop("optional_fields_not_provided", None)          # same as imputed_fields, which is kept
        view["data"] = d
    else:
        view["data"] = data
    return json.dumps(view, default=str, separators=(",", ":"))


def redact_input(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Tool input for the execution log: demographic student details are masked."""
    if tool != ML_TOOL:
        return dict(args)
    return {k: ("<redacted>" if k in DEMOGRAPHIC_ARGS else v) for k, v in args.items()}


def summarize_output(tool: str, result: ToolResult) -> dict[str, Any]:
    """Concise tool output for the execution log (no full passages, no echoed demographics)."""
    out: dict[str, Any] = {"status": result["status"], "error": result["error"]}
    d = result.get("data")
    if not isinstance(d, dict):
        return out
    if tool == ML_TOOL:
        out.update({k: d.get(k) for k in ("predicted_future_assessment_performance", "scenario", "prediction_day",
                                          "confidence_note")})
        out["warnings"] = d.get("warnings", [])
    elif tool == RAG_TOOL:
        out["results"] = [{"source": r.get("source"), "page": r.get("page"), "chunk_id": r.get("chunk_id"),
                           "similarity": r.get("similarity")} for r in d.get("results", [])]
    elif tool == GRAPH_TOOL:
        for key in ("prerequisites", "dependents", "related", "resources", "topics", "results"):
            if isinstance(d.get(key), list):
                out[key] = [r.get("name") for r in d[key]][:10]
                out["n_results"] = d.get("n_results", len(d[key]))
        if "node_types" in d and "total_nodes" in d:
            out["total_nodes"] = d["total_nodes"]
        if d.get("topic_found") and isinstance(d.get("topic"), dict):      # the log must show that the topic WAS found
            out["topic"] = d["topic"].get("name")
            out["topic_found"] = True
    return out
