"""Simple command-line interface for the advisor agent (no UI framework)."""
from __future__ import annotations

import argparse
import sys
from typing import Any, Callable

from src import config
from src.agent import state as st
from src.agent.graph import AdvisorAgent, AgentResult
from src.agent.llm import AgentConfigError

BANNER = ("Student Performance Advisor (type your question; 'quit' to exit, 'new' to start over).\n"
          "Predictions are estimates, not final grades. The knowledge base and graph hold sample content only.")


def usage_summary(result: AgentResult, max_iterations: int) -> str:
    """One line: decisions used and which tools ran (with outcome)."""
    tools = ", ".join(f"{c['tool']}[{c['status']}]" for c in result.tool_calls) or "none"
    return f"[decisions {result.iterations}/{max_iterations} | status: {result.status} | tools: {tools}]"


def format_log(entries: list[dict[str, Any]]) -> list[str]:
    lines = []
    for e in entries:
        tool = f" {e['tool']}" if e.get("tool") else ""
        err = f" ERROR: {e['error']}" if e.get("error") else ""
        lines.append(f"  #{e['iteration']} {e['action']}{tool} [{e['status']}] {e.get('summary', '')}{err}")
    return lines


def run_cli(agent: AdvisorAgent, input_fn: Callable[[str], str] = input, output_fn: Callable[[str], None] = print,
            first_question: str | None = None, verbose: bool = False, interactive: bool = True) -> int:
    """Chat loop. With `first_question` and interactive=False, answer once (clarifications still
    prompt for follow-ups). Returns a process exit code."""
    output_fn(BANNER)
    pending = first_question
    while True:
        if pending is None:
            try:
                pending = input_fn("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                output_fn("")
                return 0
        if pending.lower() in ("quit", "exit", "q"):
            return 0
        if pending.lower() == "new":
            agent.reset()
            output_fn("Started a new conversation.")
            pending = None
            continue
        if not pending:
            pending = None
            continue
        seen = len(agent.state.get("execution_log", [])) if agent.awaiting_clarification and agent.state else 0
        result = agent.ask(pending)
        if verbose:
            output_fn("Execution log:")
            for line in format_log(result.log[seen:]):
                output_fn(line)
        if result.status == st.NEEDS_CLARIFICATION:
            output_fn(f"\nAdvisor needs more information: {result.response}")
            pending = None
            if not interactive and first_question is not None:
                try:
                    pending = input_fn("Your answer> ").strip()
                except (EOFError, KeyboardInterrupt):
                    return 0
            continue
        output_fn(f"\nAdvisor:\n{result.response}\n")
        output_fn(usage_summary(result, agent.max_iterations))
        if not interactive:
            return 0 if result.status != st.ERROR else 1
        pending = None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Student Performance Advisor (LangGraph agent)")
    ap.add_argument("question", nargs="?", help="ask one question and exit (clarifications are still asked)")
    ap.add_argument("--verbose", "-v", action="store_true", help="show the per-iteration execution log")
    ap.add_argument("--max-iterations", type=int, default=None, help=f"decision limit (1-{st.MAX_ITERATIONS})")
    a = ap.parse_args(argv)
    try:
        agent = AdvisorAgent(max_iterations=a.max_iterations)
    except AgentConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Invalid option: {exc}", file=sys.stderr)
        return 2
    return run_cli(agent, first_question=a.question, verbose=a.verbose, interactive=a.question is None)


if __name__ == "__main__":
    sys.exit(main())
