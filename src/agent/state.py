"""Typed LangGraph state for the Student Performance Advisor agent.

One state object describes ONE student request, from the first decision to the final response
(including any clarification round-trips). `iteration` counts agent DECISIONS (LLM decision
calls), not tool calls: one decision may select several tools.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

MAX_ITERATIONS = 5          # hard ceiling required by the assignment

# status values
RUNNING = "running"
NEEDS_CLARIFICATION = "needs_clarification"
COMPLETED = "completed"
LIMIT_REACHED = "limit_reached"
ERROR = "error"
FINISHED = {COMPLETED, LIMIT_REACHED, ERROR}

# selected_action values
CALL_TOOLS = "call_tools"
ASK_USER = "ask_user"
FINAL_ANSWER = "final_answer"
LIMIT_BLOCKED = "limit_reached"
RETRY = "retry"             # the model answered in prose after a failed tool call; it is asked to fix the call
MAX_TOOL_RETRIES = 2        # at most two such nudges per request (each still costs one of the five decisions)


class AgentState(TypedDict, total=False):
    run_id: str
    user_request: str                       # the student's current request (first message of this request)
    messages: Annotated[list[BaseMessage], add_messages]   # conversation + tool calls/results
    iteration: int                          # decisions made so far for this request (0..max_iterations)
    max_iterations: int
    selected_action: str                    # call_tools | ask_user | final_answer | limit_reached
    pending_tool_calls: list[dict[str, Any]]    # [{"id", "name", "args"}] chosen by the last decision
    ignored_calls: list[dict[str, Any]]     # calls received but not executed, still owed a ToolMessage
    tool_results: Annotated[list[dict[str, Any]], operator.add]  # {iteration, tool, call_id, args, result{status,data,error}}
    clarification: str | None               # pending question for the student, if any
    draft_answer: str | None                # answer text proposed by the final-answer decision
    retry_count: int                        # nudges to correct a failed tool call / ask the student (max MAX_TOOL_RETRIES)
    final_response: str | None
    status: str                             # running | needs_clarification | completed | limit_reached | error
    execution_log: Annotated[list[dict[str, Any]], operator.add]
    timings: Annotated[list[dict[str, Any]], operator.add]   # timing spans (src/timing.py): operation, start, end, duration_ms, success
    errors: Annotated[list[str], operator.add]


def initial_state(run_id: str, user_request: str, messages: list[BaseMessage],
                  max_iterations: int = MAX_ITERATIONS) -> AgentState:
    return AgentState(
        run_id=run_id, user_request=user_request, messages=messages, iteration=0,
        max_iterations=max_iterations, selected_action="", pending_tool_calls=[], ignored_calls=[],
        tool_results=[], clarification=None, draft_answer=None, retry_count=0, final_response=None,
        status=RUNNING, execution_log=[], timings=[], errors=[])


def message_text(content: Any) -> str:
    """Plain text of a message whose content may be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


def serialize_state(state: AgentState) -> dict[str, Any]:
    """JSON-serializable view of the state (messages become plain dicts)."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if key == "messages":
            out[key] = [{"type": m.type, "content": message_text(m.content),
                         "tool_calls": [{"name": c["name"], "args": c["args"], "id": c["id"]}
                                        for c in getattr(m, "tool_calls", []) or []]}
                        for m in value]
        else:
            out[key] = value
    return out
