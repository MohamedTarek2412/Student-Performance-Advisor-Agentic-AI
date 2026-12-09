# Architecture - Student Performance Advisor

Diagrams use [Mermaid](https://mermaid.js.org) (rendered by GitHub, VS Code and most Markdown viewers). They describe the code as implemented; file names are given so each box can be checked.

## 1. System overview

```mermaid
flowchart TB
    student([Student])

    subgraph ui["User interfaces"]
        app["app.py - Streamlit chat<br/>(src/ui/logic.py: state, submit protocol,<br/>result and error presentation)"]
        cli["scripts/chat_agent.py - CLI<br/>(src/agent/cli.py)"]
    end

    subgraph agent["LangGraph agent - src/agent/"]
        agent_graph["AdvisorAgent / StateGraph<br/>(graph.py, state.py)"]
        llm["LLM via LangChain: Ollama (default, local),<br/>Anthropic or Gemini (optional)<br/>(llm.py, prompts.py)<br/>provider set by LLM_PROVIDER"]
        adapters["Tool adapters + argument schemas<br/>(tools.py)"]
        final["Evidence and caveat assembly<br/>(final.py)"]
        log[("logs/agent_runs.jsonl<br/>structured execution log")]
    end

    subgraph tools["Independent tools - src/tools/ (no LangGraph dependency)"]
        ml["ML regression<br/>oulad_ml_tool.py + oulad_data.py"]
        rag["ChromaDB RAG<br/>rag_tool.py + rag_loader.py"]
        kg["Neo4j knowledge graph<br/>graph_tool.py"]
    end

    subgraph stores["Storage"]
        models[("models/<br/>oulad_early.joblib<br/>oulad_midterm.joblib<br/>oulad_metrics.json")]
        chroma[("chroma_db/<br/>collection educational_docs")]
        neo[("Neo4j container<br/>docker-compose.yml<br/>namespace edu_sample")]
        oll[("Ollama container (optional profile)<br/>docker-compose.yml, volume ollama_data<br/>model qwen2.5:3b, port 11434")]
    end

    llm -. "HTTP, local" .-> oll

    data1["data/raw/oulad/ (OULAD CSVs)"] -. "scripts/train_oulad_model.py" .-> models
    data2["data/docs/ (sample documents)"] -. "scripts/ingest_docs.py" .-> chroma
    data3["data/graph/sample_graph.cypher"] -. "scripts/seed_graph.py" .-> neo

    student --> app
    student --> cli

    app --> agent_graph
    cli --> agent_graph

    agent_graph <--> llm
    agent_graph --> adapters

    adapters --> ml
    adapters --> rag
    adapters --> kg

    agent_graph --> final
    agent_graph --> log

    ml --> models
    rag --> chroma
    kg --> neo
```

All three tools return the same envelope `{status: "ok" | "error", data, error}` (`src/schemas.py`) and are tested on their own (`tests/test_oulad_*.py`, `tests/test_rag_*.py`, `tests/test_graph_tool.py`) before and independently of the agent. The agent never reimplements them: `src/agent/tools.py` validates the LLM's arguments and calls them unchanged.

## 2. Agent workflow (LangGraph)

```mermaid
flowchart TD
    S([START]) --> D["decide<br/>LLM chooses: tools / ask / answer<br/>iteration = iteration + 1"]
    D -- "call_tools" --> X["execute_tools<br/>validate arguments, run each selected tool,<br/>feed structured results back as ToolMessages"]
    D -- "ask_user, or a prose question<br/>(fallback, see below)" --> C["clarify<br/>store question, status = needs_clarification"]
    D -- "final_answer" --> F["finalize<br/>draft answer + Evidence + Notes"]
    D -- "retry<br/>(prose after a failed call,<br/>retry_count &lt; 2 and iteration &lt; 5)" --> D
    D -- "limit_reached<br/>(blocked, no LLM call)" --> F
    D -- "llm_error" --> E([END: status = error])
    X -- "iteration &lt; 5" --> D
    X -- "every call failed: unknown topic<br/>with similar names (iteration &lt; 5)" --> C
    X -- "iteration = 5" --> F
    C --> E2([END: wait for the student])
    E2 -. "student's reply: same run_id,<br/>iteration and retry_count carried over" .-> D
    F --> E3([END: completed or limit_reached])
```

The conditional edges are `route_after_decide` (from `decide`) and `route_after_tools` (from `execute_tools`) in `graph.py`; `clarify` and `finalize` go straight to END. The dotted edge is not a graph edge: `AdvisorAgent.ask()` starts the graph again with the saved state when the student answers a pending question.

**Nodes** (`src/agent/graph.py`, class `AgentRuntime`)

| Node | Calls the LLM? | Does |
|---|---|---|
| `decide` | yes (tools bound) | Increments `iteration`, asks the model for a decision, parses tool calls (at most 4 per decision; `ask_user` is ignored if tools are also requested), logs the decision. Chooses one of five outcomes: call tools, ask the student, final answer, **retry**, or (never calling the model) limit blocked. Refuses to run once `iteration >= max_iterations`. |
| `execute_tools` | no | Runs the calls of one decision **in parallel threads** (they are independent; results keep the order of the calls). Validates arguments (a bad call returns a structured `invalid_arguments` error with the missing/invalid/unknown fields and a valid example, and the tool never runs), blocks invented prediction inputs (grounded only in the student's own messages, never in agent notes), runs the adapters, never raises (errors become `{status:"error"}` results), appends a `ToolMessage` for every call, logs each call. |
| `clarify` | no | Ends the run with the question; every `ask_user` call still gets a tool result so the message history stays valid. |
| `finalize` | only to compose a forced answer | Uses the model's draft answer, or composes one (no tools bound) when the limit was hit or the draft was empty; always appends code-built **Evidence** and **Notes**. |

**State** (`src/agent/state.py`, `AgentState`, a `TypedDict`): `run_id`, `user_request`, `messages`, `iteration`, `max_iterations`, `selected_action`, `pending_tool_calls`, `ignored_calls`, `tool_results` (full envelopes), `clarification`, `draft_answer`, **`retry_count`** (nudges used, maximum 2), `final_response`, `status` (`running | needs_clarification | completed | limit_reached | error`), `execution_log`, `timings` (spans: operation, start, end, duration in ms, success), `errors`.

**Unknown topic.** If every call of a decision failed because the graph has no such topic but offered similar names, `execute_tools` sets a clarification question and the router sends the run to `clarify` (`_unknown_topic_question`): similar names are only similar spellings, not prerequisites or alternatives, so the student chooses. The reply resumes the same run.

**Constant system prompt.** The system prompt is identical for every decision; the "Decision i of 5 / LAST decision" note is the last message (`prompts.decision_note`). The model server then reuses the already processed prompt prefix (system prompt, tool definitions, earlier messages) and only processes new tokens; a note inside the system prompt used to invalidate that cache at every decision (measured in `docs/performance.md`).

**Retry self-loop.** If the model answers in prose right after a failed tool call that it could fix (`invalid_arguments`, `unknown_tool`, a bad `top_k`, ...) or that needs the student (`missing_fields`, `ungrounded_arguments`), `decide` appends a short note (marked `agent_note`, never treated as the student's words or as evidence), sets `selected_action = retry`, increments `retry_count` and the router sends the run back to `decide`. At most `MAX_TOOL_RETRIES = 2` nudges per request, none at decision 5, and never for infrastructure errors or "not found" results (`_retry_note`, `route_after_decide`).

**Prose-clarification fallback.** A small model often asks for missing information in plain text instead of calling `ask_user`. For a prediction request that names no presentation, before any tool has run, a prose reply that is a question or asks for information is accepted as the clarification (`_is_prose_clarification`): the run goes to `clarify` exactly as if `ask_user` had been called. Other prose, such as greetings or explanations, stays a normal final answer.

**Same-run resumption.** After `clarify` the run ends with status `needs_clarification`. The student's reply is appended to the same state (`AdvisorAgent.ask`), so `run_id`, `iteration`, `retry_count` and `tool_results` carry over: a clarification cannot reset the five-decision budget.

## 3. The five-decision limit

```mermaid
sequenceDiagram
    participant U as Student
    participant A as decide (LLM)
    participant T as execute_tools
    participant F as finalize
    U->>A: question (iteration 0 -> 1)
    A->>T: decision 1 selects tools
    T->>A: results (iteration 1 < 5)
    Note over A,T: decisions 2, 3, 4 repeat the same way
    A->>T: decision 5 selects tools (these still run)
    T->>F: iteration = 5, so the router skips decide
    F->>U: forced grounded answer (no tools, "may be incomplete" note)
```

- `iteration` counts **decisions**, not tool calls; one decision may select several tools. A decision is one call of the model inside `decide`, whatever it returns (tools, a question, an answer, or a prose reply that triggers a retry).
- **Retries consume the same budget.** A retry is not a free extra step: the prose reply that triggers it is one decision and the corrected call is the next one, so a request with two retries still ends after at most five decisions (`tests/test_agent_reliability.py::test_retries_are_limited_and_the_five_decision_cap_still_holds`).
- The router sends `execute_tools` to `finalize` when `iteration >= 5`; `decide` also refuses to run past the limit, so a sixth decision is impossible (`tests/test_agent.py::test_exactly_five_decisions_then_a_forced_grounded_answer`, `::test_sixth_decision_is_blocked_at_node_level`).
- Ending early is normal: a `final_answer` (or `ask_user`) decision leaves the loop at any iteration.
- A clarification ends the run. The student's reply resumes the **same** request with `iteration` carried over, so questions cannot loop; a reply that arrives when `iteration` is already 5 goes straight to the forced answer (`::test_clarification_cannot_loop_forever`).

## 3b. Timing instrumentation

Every request records spans (`src/timing.py`): `request.init`, `llm.decision` / `llm.compose` (with Ollama's own numbers: load, prompt tokens and processing time, generated tokens and time, tokens per second), `agent.execute_tools` and one `tool.<name>` per call (parallel calls overlap), `neo4j.query`, `embedding.generate`, `chroma.open_collection`, `chroma.retrieve`, `ml.model_load`, `ml.predict`, `agent.finalize` and `request.total`. Each span has its start, end, duration in milliseconds, success flag and the run id. They are returned in `AgentResult.timings` / `timing_summary` and appended, one line per request, to `logs/agent_timings.jsonl` (separate from the iteration log). No prompts, answers or reasoning are stored.

## 4. Grounding of final answers

```mermaid
flowchart LR
    r["tool_results<br/>(full envelopes in state)"] --> ok{"status = ok?"}
    ok -- "yes" --> ev["Evidence (from tools)<br/>sources, graph paths, prediction value"]
    ok -- "no" --> fail["Notes: failed tool + error code<br/>(never evidence)"]
    r --> notes["Notes<br/>prediction scope, sample-content notices,<br/>wording label, limit reached"]
    m["model-written wording"] --> chk["unsupported_claims<br/>score or document name<br/>that no ok result contains"]
    r --> chk
    chk --> notes
    m --> out["final_response"]
    ev --> out
    fail --> out
    notes --> out
```

The model writes the wording; **code** appends Evidence and Notes from the real results (`src/agent/final.py`):
- Only results with `status = ok` become Evidence; failed calls appear in Notes only, with their error code, and Notes say whether a later call of the same tool succeeded.
- When tools ran but none succeeded, Notes say that nothing in the answer is backed by tool evidence. When some succeeded, Notes say that only the Evidence section comes from tools and the rest is the assistant's wording (general advice is not a retrieved finding). A conversation without tools gets no such notes.
- `unsupported_claims` flags a "N out of 100" value that no successful prediction contains (and that the student did not state) and a document file name that no successful search returned. The check is a heuristic on the wording, not a proof of correctness.
- The prompt asks the model to start advice that no tool returned with "General advice (not from the documents):".
- A document search always returns the nearest passages, so each passage is checked against the relevance threshold calibrated for the embedding model (`rag_tool.CALIBRATED_MIN_SIMILARITY`, evaluated in `tests/test_rag_relevance.py`). Passages below it are not evidence; when nothing reaches it the answer says the knowledge base does not contain the information.
- The prediction evidence lists the inputs actually used, and the Notes list the optional fields that were not provided and therefore filled by the model's preprocessing with typical training values. Required fields are never defaulted.
- Prediction arguments that cannot come from the student's own messages are blocked before the ML tool runs (`src/agent/tools.py::ungrounded_ml_args`).

## 5. Streamlit interaction

```mermaid
sequenceDiagram
    participant U as Student
    participant P as app.py (rerun 1)
    participant Q as app.py (rerun 2)
    participant L as src/ui/logic.py
    participant G as AdvisorAgent
    U->>P: types a message (or clicks an example)
    P->>L: queue_user_message (ignored if one is pending)
    P->>P: st.rerun() with input and buttons disabled
    Q->>L: process_pending
    L->>G: agent.ask(text) - resumes a pending clarification by itself
    G-->>L: AgentResult
    L-->>Q: reply stored in session_state before anything else
    Q->>U: re-render: answer, warnings, Execution details
```

## 6. Storage and generated artifacts

| Artifact | Location | Built by | In git? |
|---|---|---|---|
| ML models + metrics | `models/` | `scripts/train_oulad_model.py` | yes (3 MB) |
| OULAD dataset | `data/raw/oulad/` | manual download (see README) | no (450 MB) |
| Click-log cache | `data/processed/` | first training run | no |
| Vector database | `chroma_db/` | `scripts/ingest_docs.py` | no (rebuildable) |
| Graph data | Neo4j volume `neo4j_data` | `scripts/seed_graph.py` | no (seed script is) |
| Execution log | `logs/agent_runs.jsonl` | the agent at run time | no (a sample is in `logs/samples/`) |
| Test logs | `logs/test_runs/` | pytest runs | yes |
