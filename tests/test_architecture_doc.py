"""docs/architecture.md must describe the graph that is actually compiled (nodes, state fields, retry, budget)."""
import re
from pathlib import Path

from src.agent import AdvisorAgent, state as st
from tests.agent_helpers import FakeTools, ScriptedLLM

DOC = (Path(__file__).resolve().parent.parent / "docs" / "architecture.md").read_text(encoding="utf-8")


def test_every_compiled_node_is_in_the_workflow_diagram():
    agent = AdvisorAgent(llm=ScriptedLLM([]), tools=FakeTools().specs(), log_path=None)
    nodes = {n for n in agent.graph.get_graph().nodes if not n.startswith("__")}
    assert nodes == {"decide", "execute_tools", "clarify", "finalize"}
    workflow = DOC.split("## 2. Agent workflow")[1].split("## 3.")[0]
    assert all(re.search(rf"\b{n}\b", workflow) for n in nodes)


def test_every_state_field_is_documented():
    missing = [f for f in st.AgentState.__annotations__ if f"`{f}`" not in DOC and f"**`{f}`**" not in DOC]
    assert not missing, missing


def test_retry_budget_and_fallbacks_are_documented_with_the_real_constants():
    assert f"MAX_TOOL_RETRIES = {st.MAX_TOOL_RETRIES}" in DOC and st.MAX_ITERATIONS == 5
    for phrase in ("Retry self-loop", "Prose-clarification fallback", "Same-run resumption", "Retries consume the same budget",
                   "retry_count", "route_after_decide", "route_after_tools"):
        assert phrase in DOC, phrase
    assert "retry" in DOC.split("## 2. Agent workflow")[1].split("**Nodes**")[0]          # the diagram itself shows the loop
