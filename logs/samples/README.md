# Sample execution log

`live_qwen2.5-3b_agent_runs.jsonl` — 22 log entries from **four real runs of the agent with a real local LLM
(`qwen2.5:3b` via Ollama)**, copied unchanged from the agent's own log (`logs/agent_runs.jsonl` format) on 2026-12-02/03.
Only a `scenario` letter (and, in two places, a `sample_note`) was added. They show every field the assignment
asks for: `iteration`, `action` (the selected action: `decide`, `tool_call`, `ask_user`, `finalize`), `tool`,
`tool_input` (sanitized), `tool_output` (a structured summary, never full passages), `status`, `error`, `timestamp`,
plus a short `summary` of each decision (not the model's reasoning).

| Run | Scenario | What it shows | Caveat |
|---|---|---|---|
| `4a2280990e85` | A | graph question: decision 1 calls `query_knowledge_graph` with `query_type=prerequisites`, decision 2 answers | real graph tool (Neo4j) |
| `a9e0294a9dc0` | B | invalid call -> structured error -> `retry` decision -> corrected call -> answer (4 decisions) | **decision 1 was injected by the test harness**; decisions 2-4 are the real model |
| `b6a845232b2f` | D | `ask_user` (clarification), the student's reply resumes the SAME run, prediction, answer (iterations 1 to 3) | the question was asked in prose and accepted by the clarification fallback |
| `67fb726bc7be` | F | one decision calls the ML tool and the document search, then answers | real ML model; the **document search was a canned stand-in** |

Not shown: the Graph + RAG scenario (E), which timed out on the 8 GB test machine and is **unverified**.

Privacy: the logs contain only module codes, presentation codes and graph topic names (no names, e-mail addresses,
student identifiers, keys or tokens). In general the agent masks demographic prediction inputs (`<redacted>`) before logging.

## Writing and reading your own log
Every run appends to `logs/agent_runs.jsonl` (git-ignored, one JSON object per line). Inspect it with:

```powershell
.\.venv\Scripts\python.exe scripts/chat_agent.py "What should I learn before Machine Learning Concepts?" -v
Get-Content logs\agent_runs.jsonl -Tail 8
```
In the Streamlit app, open **Execution details** under an answer.
