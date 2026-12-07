"""Test doubles for the agent: a scripted chat model and canned tools. No network, no paid API."""
import uuid
from typing import Any, Callable

from langchain_core.messages import AIMessage

from src.agent.tools import ASK_TOOL, GRAPH_TOOL, ML_TOOL, RAG_TOOL, ToolSpec, build_tools
from src.schemas import error, ok


class _Decider:
    def __init__(self, parent: "ScriptedLLM"):
        self.parent = parent

    def invoke(self, messages: list, **kw: Any) -> AIMessage:
        self.parent.decision_inputs.append(messages)
        return self.parent._next()


class ScriptedLLM:
    """Stands in for the chat model. `script` items: AIMessage, Exception, or callable(messages)->AIMessage.
    Decisions go through bind_tools(...).invoke; the final-composition call uses plain invoke."""

    def __init__(self, script: list, plain: list | None = None):
        self.script = list(script)
        self.plain_script = None if plain is None else list(plain)   # separate queue for the composition call
        self.decision_inputs: list[list] = []
        self.plain_inputs: list[list] = []
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools: list, **kw: Any) -> _Decider:
        self.bound_tool_names = [t.name for t in tools]
        return _Decider(self)

    def invoke(self, messages: list, **kw: Any) -> AIMessage:
        self.plain_inputs.append(messages)
        return self._next(self.plain_script)

    def _next(self, queue: list | None = None) -> AIMessage:
        queue = self.script if queue is None else queue
        if not queue:
            raise AssertionError("scripted LLM ran out of responses (an unexpected extra LLM call)")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item(self.decision_inputs[-1] if self.decision_inputs else []) if callable(item) else item

    @property
    def n_decisions(self) -> int:
        return len(self.decision_inputs)

    @property
    def n_plain(self) -> int:
        return len(self.plain_inputs)


def without_notes(messages: list) -> list:
    """The conversation as the model sees it, minus the agent's own notes (the per-decision note and retry nudges)."""
    return [m for m in messages if not (getattr(m, "additional_kwargs", None) or {}).get("agent_note")]


def call(*pairs: tuple[str, dict]) -> AIMessage:
    """One decision selecting one or more tools."""
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"call_{uuid.uuid4().hex[:8]}"} for n, a in pairs])


def ask(question: str) -> AIMessage:
    return call((ASK_TOOL, {"question": question}))


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


# ----------------------------------------------------------------------------- canned tool results
def ml_ok(scenario: str = "early", value: float = 73.03) -> dict:
    return ok({
        "predicted_future_assessment_performance": value, "target": "Future Assessment Performance",
        "scale": "0-100", "scenario": scenario, "prediction_day": 0 if scenario == "early" else 100,
        "label": "PREDICTION - a statistical estimate, not an actual result",
        "scope_caveat": "Valid only for students who remain enrolled and keep submitting TMA/CMA assessments. "
                        "It does not predict withdrawal or dropout.",
        "confidence_note": "Low-confidence estimate: only pre-start information was used." if scenario == "early"
        else "Moderate-confidence estimate using in-course information.",
        "warnings": [], "inputs_used": {"code_module": "BBB", "gender": "F"}, "ignored_fields": [],
        "optional_fields_not_provided": ["age_band"], "model_test_metrics": {"mae": 11.7, "rmse": 15.3, "r2": 0.17},
        "baseline_test_metrics": {"mae": 13.1, "rmse": 16.9, "r2": 0.0}})


def rag_ok() -> dict:
    res = [{"text": "Plan your week and block study sessions in a calendar.", "source": "time_management_and_planning.md",
            "page": None, "title": "Time Management and Weekly Planning (Sample)", "doc_id": "d1", "chunk_id": "d1:0000",
            "chunk_index": 0, "distance": 0.39, "similarity": 0.61, "metadata": {"file_type": "md"}},
           {"text": "Submit every assignment, even when it is not perfect.", "source": "staying_on_track_online_courses.txt",
            "page": None, "title": None, "doc_id": "d2", "chunk_id": "d2:0001", "chunk_index": 1, "distance": 0.5,
            "similarity": 0.5, "metadata": {"file_type": "txt"}}]
    return ok({"query": "q", "top_k": 4, "collection": "educational_docs", "embedding_model": "m",
               "score_note": "similarity = 1 - cosine distance", "results": res})


def graph_ok() -> dict:
    return ok({"topic": {"id": "topic-ml-concepts", "name": "Machine Learning Concepts", "difficulty": 2,
                         "description": "d", "subject": "Machine Learning", "skills": ["Building Predictive Models"]},
               "max_depth": 3, "n_results": 2,
               "prerequisites": [
                   {"id": "topic-numpy-arrays", "name": "NumPy Arrays", "difficulty": 3, "description": "long text",
                    "subject": "Python Programming", "distance": 2, "direct": False,
                    "path": ["NumPy Arrays", "Pandas DataFrames", "Machine Learning Concepts"]},
                   {"id": "topic-pandas-dataframes", "name": "Pandas DataFrames", "difficulty": 3, "description": "long text",
                    "subject": "Python Programming", "distance": 1, "direct": True,
                    "path": ["Pandas DataFrames", "Machine Learning Concepts"]}]})


class FakeTools:
    """Real argument schemas (so validation is exercised) with canned or scripted results."""

    def __init__(self, ml: Any = None, rag: Any = None, graph: Any = None):
        self.calls: dict[str, list[dict]] = {ML_TOOL: [], RAG_TOOL: [], GRAPH_TOOL: []}
        self._impl = {ML_TOOL: ml or (lambda a: ml_ok()), RAG_TOOL: rag or (lambda a: rag_ok()),
                      GRAPH_TOOL: graph or (lambda a: graph_ok())}

    def specs(self) -> dict[str, ToolSpec]:
        base = build_tools()
        out: dict[str, ToolSpec] = {}
        for name in (ML_TOOL, RAG_TOOL, GRAPH_TOOL):
            def func(args: dict, _n: str = name) -> dict:
                self.calls[_n].append(dict(args))
                res = self._impl[_n]
                return res(args) if callable(res) else res
            out[name] = ToolSpec(name, base[name].description, base[name].args_schema, func)
        out[ASK_TOOL] = base[ASK_TOOL]
        return out

    def count(self, name: str) -> int:
        return len(self.calls[name])

    @property
    def total(self) -> int:
        return sum(len(v) for v in self.calls.values())


def failing(message: str = "boom") -> Callable[[dict], dict]:
    def f(_: dict) -> dict:
        raise RuntimeError(message)
    return f


def err_result(code: str = "chroma_error: down") -> dict:
    return error(code)
