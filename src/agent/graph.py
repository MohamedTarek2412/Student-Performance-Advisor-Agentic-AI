"""The LangGraph workflow of the Student Performance Advisor.

                      +-------------------------------+
        START -> decide ---- call_tools ----> execute_tools --+
                  | ^  |                                       |
                  | |  +-- ask_user ----> clarify -> END       |
                  | +---------- (iteration < max) -------------+
                  |                                  (iteration >= max)
                  +-- final_answer / limit ----> finalize <-----+
                                                    |
                                                   END

`decide` is the ONLY node that calls the LLM to make a decision, and it increments `iteration`
each time. The router sends the run to `finalize` as soon as `iteration` reaches the maximum
(5), so a sixth decision can never happen; `decide` itself also refuses to run past the limit.
One decision may select several tools; they run in `execute_tools` within the same iteration.
`clarify` ends the run and waits for the student; the follow-up answer resumes the SAME request
with the iteration counter carried over, so clarifications cannot loop forever.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from src import config
from src.agent import state as st
from src.agent.final import assemble_final
from src.agent.llm import build_default_llm, redact_secrets
from src.agent.prompts import (FINALIZE_PROMPT, LIMIT_REASON, RETRY_ASK_NOTE, RETRY_CORRECT_NOTE,
                               decision_system_prompt)
from src.agent.state import AgentState, message_text
from src.agent.tools import (ASK_TOOL, ToolConfig, ToolSpec, build_tools, compact_for_llm, error_kind, redact_input,
                             run_tool, summarize_output)
from src.logging_utils import get_logger, make_log_entry, write_log_entry

logger = get_logger(__name__)

MAX_CALLS_PER_DECISION = 4
LLM_ERROR = "llm_error"
HISTORY_MESSAGES = 6        # previous turns kept for context (student questions + final answers only)
# A student asking for a prediction: if the model then only asks a question in prose, that question is a clarification.
PREDICTION_REQUEST = re.compile(r"\b(predict\w*|estimate\w*|forecast\w*|how (?:will|would|am) i (?:do|doing)|"
                                r"my (?:performance|grade|grades|score|scores|results?))\b", re.IGNORECASE)
ASKING_FOR_INFO = re.compile(r"\b(please (?:provide|tell|give|share|let me know)|i need|could you|can you tell|"
                             r"let me know|which module|what module)\b", re.IGNORECASE)
PRESENTATION_GIVEN = re.compile(r"\b(?:19|20)\d{2}[A-Za-z]\b")      # e.g. 2014J: the student already named it


def is_agent_note(message: BaseMessage) -> bool:
    """Instruction the agent itself added to the conversation (never the student's words, never evidence)."""
    return bool(getattr(message, "additional_kwargs", {}).get("agent_note"))


def student_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    return [m for m in messages if isinstance(m, HumanMessage) and not is_agent_note(m)]


class AgentRuntime:
    """Graph nodes plus the dependencies they share (LLM, tools, log file)."""

    def __init__(self, llm: Any, tools: dict[str, ToolSpec], max_iterations: int, log_path: Path | str | None):
        self.llm = llm
        self.tools = tools
        self.max_iterations = max_iterations
        self.log_path = Path(log_path) if log_path else None
        self.decider = llm.bind_tools([spec.as_langchain_tool() for spec in tools.values()])

    # ------------------------------------------------------------------ logging
    def _log(self, state: AgentState, iteration: int, action: str, *, tool: str | None = None, tool_input: Any = None,
             tool_output: Any = None, status: str = "ok", error: str | None = None, summary: str = "") -> dict[str, Any]:
        entry = make_log_entry(state.get("run_id", ""), iteration, action, tool=tool, tool_input=tool_input,
                               tool_output=tool_output, status=status, error=error)
        entry["summary"] = summary
        if self.log_path is not None:
            write_log_entry(entry, self.log_path)
        logger.info("iter %s %s %s %s %s", iteration, action, tool or "", status, summary[:100])
        return entry

    # ------------------------------------------------------------------ decide
    def decide(self, state: AgentState) -> dict[str, Any]:
        i = state.get("iteration", 0)
        if i >= self.max_iterations:     # a sixth decision is never made
            entry = self._log(state, i, "decision_blocked", status="blocked",
                              summary=f"decision limit of {self.max_iterations} reached; no further decision")
            return {"selected_action": st.LIMIT_BLOCKED, "execution_log": [entry]}
        i += 1
        system = SystemMessage(decision_system_prompt(i, self.max_iterations, len(state.get("tool_results", []))))
        try:
            ai: AIMessage = self.decider.invoke([system] + list(state["messages"]))
        except Exception as exc:
            err = f"{type(exc).__name__}: {redact_secrets(str(exc))[:200]}"   # never log an API key
            msg = ("I could not get a decision from the language model, so I cannot answer right now "
                   f"({type(exc).__name__}). Check the API key, model name and network, then try again.")
            entry = self._log(state, i, "decide", status="error", error=err, summary="language model call failed")
            return {"iteration": i, "selected_action": LLM_ERROR, "status": st.ERROR, "final_response": msg,
                    "errors": [err], "execution_log": [entry]}

        calls = [{"id": c["id"], "name": c["name"], "args": dict(c.get("args") or {})} for c in (ai.tool_calls or [])]
        data_calls = [c for c in calls if c["name"] != ASK_TOOL]
        ask_calls = [c for c in calls if c["name"] == ASK_TOOL]
        update: dict[str, Any] = {"iteration": i, "messages": [ai], "clarification": None, "draft_answer": None,
                                  "pending_tool_calls": [], "ignored_calls": []}
        if data_calls:                                   # tools win over a simultaneous question
            run, skipped = data_calls[:MAX_CALLS_PER_DECISION], data_calls[MAX_CALLS_PER_DECISION:]
            update["selected_action"] = st.CALL_TOOLS
            update["pending_tool_calls"] = run
            update["ignored_calls"] = (
                [dict(c, reason=f"skipped: at most {MAX_CALLS_PER_DECISION} tool calls per decision") for c in skipped]
                + [dict(c, reason="not asked now: tools were requested in the same decision; ask in a later decision if still needed")
                   for c in ask_calls])
            summary = "call tools: " + ", ".join(c["name"] for c in run)
            detail = [{"tool": c["name"], "args": redact_input(c["name"], c["args"])} for c in run]
        elif ask_calls:
            question = str(ask_calls[0]["args"].get("question") or "").strip() or "Could you give me more detail?"
            update.update(selected_action=st.ASK_USER, clarification=question,
                          ignored_calls=[dict(c, reason="") for c in ask_calls])
            summary, detail = f"ask the student: {question}", {"question": question}
        else:
            text = message_text(ai.content).strip()
            nudge = self._retry_note(state, i)
            if nudge:                                    # prose after a failed call: one more try, still counted
                note, code = nudge
                update.update(selected_action=st.RETRY, retry_count=state.get("retry_count", 0) + 1,
                              messages=[ai, HumanMessage(content=note, additional_kwargs={"agent_note": True})])
                summary, detail = f"retry: asked the model to {'ask the student' if note == RETRY_ASK_NOTE else 'correct the call'} ({code})", None
            elif self._is_prose_clarification(state, text):   # asked in plain text instead of calling ask_user
                update.update(selected_action=st.ASK_USER, clarification=text)
                summary, detail = f"ask the student: {text}", {"question": text}
            else:
                update.update(selected_action=st.FINAL_ANSWER, draft_answer=text)
                summary, detail = "final answer", None
        entry = self._log(state, i, "decide", tool=",".join(c["name"] for c in data_calls) or None,
                          tool_input=detail, summary=summary)
        update["execution_log"] = [entry]
        return update

    # ------------------------------------------------------------------ retry / clarification helpers
    def _retry_note(self, state: AgentState, i: int) -> tuple[str, str] | None:
        """(note, error code) when the model answered in prose right after a failed tool call that it could still fix
        or that needs the student, there are retries left, and a further decision fits in the limit."""
        if state.get("retry_count", 0) >= st.MAX_TOOL_RETRIES or i >= self.max_iterations:
            return None
        failed = [(error_kind(r["result"]), r["result"]["error"]) for r in state.get("tool_results", [])
                  if r["iteration"] == i - 1 and r["result"]["status"] != "ok"]
        kinds = [k for k, _ in failed if k]
        if not kinds:
            return None
        code = next(e for k, e in failed if k)
        return (RETRY_ASK_NOTE if "ask" in kinds and "correct" not in kinds else RETRY_CORRECT_NOTE), str(code).split(":")[0]

    @staticmethod
    def _is_prose_clarification(state: AgentState, text: str) -> bool:
        """A small model sometimes asks for missing prediction details in plain text instead of calling ask_user.
        Only for a prediction request that names no presentation, before any tool ran, when the reply is a question
        or a request for information ("Please provide ...")."""
        if state.get("tool_results") or not (text.endswith("?") or ASKING_FOR_INFO.search(text)):
            return False
        asked = " ".join(message_text(m.content) for m in student_messages(state["messages"]))
        return bool(PREDICTION_REQUEST.search(asked)) and not PRESENTATION_GIVEN.search(asked)

    # ------------------------------------------------------------------ execute tools
    def execute_tools(self, state: AgentState) -> dict[str, Any]:
        i = state["iteration"]
        student_text = " ".join(message_text(m.content) for m in student_messages(state["messages"]))
        results, messages, entries = [], [], []
        for call in state.get("pending_tool_calls", []):
            result = run_tool(self.tools, call["name"], call["args"], student_text)
            results.append({"iteration": i, "tool": call["name"], "call_id": call["id"], "args": call["args"],
                            "result": result})
            messages.append(ToolMessage(content=compact_for_llm(call["name"], result), tool_call_id=call["id"],
                                        name=call["name"], status="success" if result["status"] == "ok" else "error"))
            entries.append(self._log(
                state, i, "tool_call", tool=call["name"], tool_input=redact_input(call["name"], call["args"]),
                tool_output=summarize_output(call["name"], result), status=result["status"], error=result["error"],
                summary=f"{call['name']} -> {result['status']}"))
        for call in state.get("ignored_calls", []):
            messages.append(ToolMessage(content=json.dumps({"status": "skipped", "reason": call.get("reason", "")}),
                                        tool_call_id=call["id"], name=call["name"], status="error"))
            entries.append(self._log(state, i, "tool_skipped", tool=call["name"], status="skipped",
                                     summary=call.get("reason", "")))
        return {"tool_results": results, "messages": messages, "pending_tool_calls": [], "ignored_calls": [],
                "execution_log": entries}

    # ------------------------------------------------------------------ clarify
    def clarify(self, state: AgentState) -> dict[str, Any]:
        msgs = []
        for n, call in enumerate(state.get("ignored_calls", [])):
            content = ("Question shown to the student; their reply follows in the next message." if n == 0
                       else "Not asked: only one question at a time.")
            msgs.append(ToolMessage(content=content, tool_call_id=call["id"], name=ASK_TOOL))
        entry = self._log(state, state["iteration"], "ask_user", status=st.NEEDS_CLARIFICATION,
                          summary=f"waiting for the student: {state.get('clarification')}")
        return {"messages": msgs, "ignored_calls": [], "status": st.NEEDS_CLARIFICATION, "execution_log": [entry]}

    # ------------------------------------------------------------------ finalize
    def _compose(self, state: AgentState, limit: bool) -> str:
        results = [{"tool": r["tool"], "iteration": r["iteration"], "input": redact_input(r["tool"], r["args"]),
                    "result": json.loads(compact_for_llm(r["tool"], r["result"]))} for r in state.get("tool_results", [])]
        prior = [f"{m.type}: {message_text(m.content)}" for m in state["messages"]
                 if (isinstance(m, HumanMessage) and not is_agent_note(m)) or (isinstance(m, AIMessage) and not m.tool_calls)]
        reason = LIMIT_REASON.format(n=self.max_iterations) if limit else ""
        if state.get("clarification"):
            reason += f" The student has not answered: \"{state['clarification']}\""
        body = ("Conversation:\n" + "\n".join(prior[-6:]) + "\n\nTool results (JSON):\n"
                + json.dumps(results, default=str, separators=(",", ":")) + "\n\nWrite the final answer.")
        try:
            out = self.llm.invoke([SystemMessage(FINALIZE_PROMPT.format(reason=reason)), HumanMessage(body)])
            return message_text(out.content).strip()
        except Exception as exc:
            logger.warning("final composition failed: %s", type(exc).__name__)
            return ""

    def finalize(self, state: AgentState) -> dict[str, Any]:
        i = state.get("iteration", 0)
        has_draft = state.get("selected_action") == st.FINAL_ANSWER and bool((state.get("draft_answer") or "").strip())
        limit = state.get("selected_action") != st.FINAL_ANSWER
        answer = state["draft_answer"] if has_draft else self._compose(state, limit)
        final = assemble_final(answer, state, limit_reached=limit)
        status = st.LIMIT_REACHED if limit else st.COMPLETED
        entry = self._log(state, i, "finalize", status=status,
                          summary="forced final answer: decision limit reached" if limit else "final answer assembled")
        return {"final_response": final, "status": status, "messages": [AIMessage(content=final)],
                "execution_log": [entry]}

    # ------------------------------------------------------------------ routing
    @staticmethod
    def route_after_decide(state: AgentState) -> str:
        if state.get("selected_action") == st.RETRY:     # one more decision, only if the limit still allows it
            return "decide" if state.get("iteration", 0) < state.get("max_iterations", st.MAX_ITERATIONS) else "finalize"
        return {st.CALL_TOOLS: "execute_tools", st.ASK_USER: "clarify", st.FINAL_ANSWER: "finalize",
                st.LIMIT_BLOCKED: "finalize"}.get(state.get("selected_action", ""), END)

    @staticmethod
    def route_after_tools(state: AgentState) -> str:
        return "finalize" if state.get("iteration", 0) >= state.get("max_iterations", st.MAX_ITERATIONS) else "decide"

    def build(self) -> Any:
        g = StateGraph(AgentState)
        g.add_node("decide", self.decide)
        g.add_node("execute_tools", self.execute_tools)
        g.add_node("clarify", self.clarify)
        g.add_node("finalize", self.finalize)
        g.add_edge(START, "decide")
        g.add_conditional_edges("decide", self.route_after_decide,
                                {"execute_tools": "execute_tools", "clarify": "clarify", "finalize": "finalize",
                                 "decide": "decide", END: END})
        g.add_conditional_edges("execute_tools", self.route_after_tools, {"decide": "decide", "finalize": "finalize"})
        g.add_edge("clarify", END)
        g.add_edge("finalize", END)
        return g.compile()


# ----------------------------------------------------------------------------- public agent
@dataclass
class AgentResult:
    status: str                      # completed | needs_clarification | limit_reached | error
    response: str                    # final answer, or the clarification question
    iterations: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)   # [{iteration, tool, status}]
    log: list[dict[str, Any]] = field(default_factory=list)
    state: AgentState | None = None


class AdvisorAgent:
    """Stateful wrapper: `ask()` runs the graph for one student message, handling clarifications."""

    def __init__(self, llm: Any = None, tools: dict[str, ToolSpec] | None = None, tool_config: ToolConfig | None = None,
                 max_iterations: int | None = None, log_path: Path | str | None = "default"):
        mi = config.MAX_ITERATIONS if max_iterations is None else max_iterations
        if isinstance(mi, bool) or not isinstance(mi, int) or not 1 <= mi <= st.MAX_ITERATIONS:
            raise ValueError(f"max_iterations must be an integer between 1 and {st.MAX_ITERATIONS}")
        self.max_iterations = mi
        self.llm = llm if llm is not None else build_default_llm()       # AgentConfigError if no API key
        self.tools = tools if tools is not None else build_tools(tool_config)
        path = None if log_path is None else (config.LOG_DIR / "agent_runs.jsonl" if log_path == "default" else log_path)
        self.runtime = AgentRuntime(self.llm, self.tools, mi, path)
        self.graph = self.runtime.build()
        self._history: list[BaseMessage] = []
        self.state: AgentState | None = None

    def reset(self) -> None:
        self._history, self.state = [], None

    @property
    def awaiting_clarification(self) -> bool:
        return bool(self.state and self.state.get("status") == st.NEEDS_CLARIFICATION)

    def ask(self, text: str) -> AgentResult:
        text = (text or "").strip()
        if not text:
            return AgentResult(st.ERROR, "Please type a question.", 0)
        if self.awaiting_clarification:                  # the student is answering our question: same request
            prev = self.state
            start = AgentState(**{**prev, "messages": list(prev["messages"]) + [HumanMessage(content=text)],
                                  "status": st.RUNNING, "selected_action": "", "draft_answer": None})
        else:
            start = st.initial_state(uuid.uuid4().hex[:12], text, self._history + [HumanMessage(content=text)],
                                     self.max_iterations)
        out: AgentState = self.graph.invoke(start, config={"recursion_limit": 60})
        self.state = out
        status = out.get("status", st.ERROR)
        if status in st.FINISHED:
            self._history = (self._history + [HumanMessage(content=out.get("user_request", text)),
                                              AIMessage(content=out.get("final_response") or "")])[-HISTORY_MESSAGES:]
            self.state = None if status == st.ERROR else out
        response = out.get("clarification") if status == st.NEEDS_CLARIFICATION else out.get("final_response")
        return AgentResult(
            status=status, response=response or "", iterations=out.get("iteration", 0),
            tool_calls=[{"iteration": r["iteration"], "tool": r["tool"], "status": r["result"]["status"]}
                        for r in out.get("tool_results", [])],
            log=list(out.get("execution_log", [])), state=out)
