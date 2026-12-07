"""Student Performance Advisor - Streamlit chat interface.

Run:  streamlit run app.py

A thin view over the existing LangGraph agent (src/agent). All behaviour that can be tested
without a browser lives in src/ui/logic.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.ui import logic as ui  # noqa: E402

st.set_page_config(page_title=ui.APP_NAME, page_icon="🎓", layout="centered", initial_sidebar_state="expanded")

STATUS_TEXT = {"completed": "Answered", "needs_clarification": "Waiting for your answer",
               "limit_reached": "Stopped at the decision limit (the answer may be incomplete)", "error": "Failed"}


def cell(value: object) -> str:
    return str(value).replace("|", "/").replace("\n", " ").replace("$", "\\$")


def render_trace(t: dict) -> None:
    n = len(t["tools"])
    title = f"Execution details: {t['decisions']} / {t['max_decisions']} decisions, {n} tool call{'' if n == 1 else 's'}"
    with st.expander(title):
        st.markdown(f"**Decisions used:** {t['decisions']} of {t['max_decisions']}  \n"
                    f"**Outcome:** {STATUS_TEXT.get(t['status'], t['status'])}")
        if t["tools"]:
            rows = ["| Decision | Tool | Input | Status |", "|---|---|---|---|"]
            for x in t["tools"]:
                status = "ok" if x["status"] == "ok" else f"failed ({x['error']})"
                rows.append(f"| {x['iteration']} | {cell(x['tool'])} | {cell(x['input'])} | {cell(status)} |")
            st.markdown("\n".join(rows))
        else:
            st.caption("No tools were needed for this answer.")
        p = t["prediction"]
        if p:
            st.markdown(f"**Prediction:** {p['scenario']} scenario (day {p['day']}), estimated "
                        f"**{p['value']} / 100** future assessment performance.")
            st.caption(p["confidence_note"] + " This is an estimate, not a final grade, and it does not predict withdrawal.")
        if t["sources"]:
            st.markdown("**Retrieved sources**")
            st.markdown("\n".join(
                f"- {cell(s['source'])}" + (f", page {s['page']}" if s.get("page") is not None else "")
                + (f" - {cell(s['title'])}" if s.get("title") else "") + f" (passage `{s['chunk_id']}`, similarity {s['similarity']})"
                for s in t["sources"]))
        if t["graph"]:
            st.markdown("**Knowledge-graph relationships**")
            st.code("\n".join(t["graph"]), language=None, wrap_lines=True)
        if t["sample_content"]:
            st.caption("Sample educational content was used: demonstration material, not an authoritative source.")
        if t["steps"]:
            st.caption("Steps: " + " | ".join(t["steps"]))


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        if msg["kind"] == "error":
            st.error(ui.safe_markdown(msg["content"]))
        else:
            st.markdown(ui.safe_markdown(msg["content"]))
        for issue in msg.get("issues", []):
            st.warning(f"**{issue['tool']}:** {issue['message']}")
        if msg.get("trace"):
            render_trace(msg["trace"])


def render_examples(ss, prefix: str, disabled: bool) -> None:
    for i, q in enumerate(ui.EXAMPLES):
        if st.button(q, key=f"{prefix}_{i}", disabled=disabled, use_container_width=True):
            if ui.queue_user_message(ss, q):
                st.rerun()


def render_sidebar(ss, pending: bool) -> None:
    with st.sidebar:
        st.markdown("### About this advisor")
        st.write(ui.DESCRIPTION)
        st.button("New conversation", on_click=ui.new_conversation, args=(ss,), use_container_width=True,
                  disabled=pending or not ss["messages"])
        st.markdown("#### Prediction limitations")
        st.info(ui.PREDICTION_LIMITS)
        st.caption(ui.SAMPLE_NOTICE)
        if ss["messages"] and ss.get("agent") is not None:
            with st.expander("Example questions"):
                render_examples(ss, "ex_side", pending)
        with st.expander("Check services"):
            if st.button("Run check", key="svc_check", disabled=pending):
                ss["services"] = ui.service_status()
            if ss.get("services"):
                for name, s in ss["services"].items():
                    (st.success if s["ok"] else st.warning)(f"**{name}:** {s['detail']}" + ("" if s["ok"] else f"  \n{s['fix']}"))
            else:
                st.caption("Checks the API key setting, prediction models, document index and Neo4j.")
        st.caption(ui.MEMORY_NOTICE)
        st.caption(f"Model: {config.LLM_MODEL}. At most {config.MAX_ITERATIONS} agent decisions per question.")


def main() -> None:
    ss = st.session_state
    ui.init_state(ss)
    agent = ui.ensure_agent(ss, prewarm=True)
    pending = bool(ss["pending_input"])
    render_sidebar(ss, pending)

    st.title(ui.APP_NAME)
    st.caption("An agentic AI advisor: it chooses between a performance predictor, study-document search and a knowledge graph.")
    if ss["startup_error"]:
        st.error(ss["startup_error"])

    if not ss["messages"]:
        st.markdown("Ask a question, or try one of these:")
        render_examples(ss, "ex_main", pending or agent is None)
        st.caption("Predictions are estimates, not final grades. Documents and graph data are sample content.")
    for msg in ss["messages"]:
        render_message(msg)

    if ui.awaiting_clarification(ss) and not pending:
        st.info("The advisor asked you a question. Your next message answers it and **continues the same request**. "
                "Use 'New conversation' to start over.")
    text = st.chat_input("Type your answer..." if ui.awaiting_clarification(ss) else "Ask about your performance, "
                         "prerequisites or study tips...", disabled=agent is None or pending, max_chars=ui.MAX_INPUT_CHARS)
    if text and ui.queue_user_message(ss, text):
        st.rerun()                                   # phase 1 done: re-render with the input disabled
    if pending:                                      # phase 2: run the agent exactly once for the queued message
        with st.chat_message("assistant"):
            with st.spinner("The advisor is working on your question..."):
                ui.process_pending(ss)
        st.rerun()


main()
