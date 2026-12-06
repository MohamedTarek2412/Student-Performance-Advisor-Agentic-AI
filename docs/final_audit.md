# Final audit (Phase 7)

Scope: every requirement and deliverable in `CLAUDE.md`, plus the integration, UI, repository and live-LLM checks requested for the final phase.
Statuses: **PASS** implemented and verified, **PARTIAL** implemented but not fully verified, **FAIL** missing or broken.
Verdict: **READY WITH LIMITATIONS**. The tools, the workflow and the safeguards are verified by 682 automated tests; the behaviour of a real language model is only partly verified (`qwen2.5:3b`, six hand-run scenarios; see section 4 and Addenda 2-4).

> **How to read this file.** Sections 1-3 are the Phase 7 snapshot, kept for history, with the rows that have since changed updated in place (marked *updated*). Section 4 and its addenda give the current live-LLM evidence, and Addendum 4 lists what the final completion sprint changed. Current test numbers: **682 passed, 0 failed, 0 skipped** (`logs/test_runs/phase13_categories_pytest.log`).

## 1. Requirement checklist

### Technology stack (`CLAUDE.md` section 2)
| Item | Status | Evidence |
|---|---|---|
| Python 3.11 | PASS | `.venv` is Python 3.11.9 (`python --version`); README uses `py -3.11` |
| LangGraph orchestration | PASS | `src/agent/graph.py` (`StateGraph`, 4 nodes, conditional edges) |
| LangChain LLM/tool integration | PASS *(updated)* | `src/agent/tools.py` (`StructuredTool`, pydantic schemas), `src/agent/llm.py` (`ChatOllama` by default, `ChatAnthropic` and `ChatGoogleGenerativeAI` optional), message classes |
| scikit-learn, Pandas | PASS | `src/tools/oulad_ml_tool.py`, `src/tools/oulad_data.py` |
| ChromaDB, Sentence Transformers | PASS | `src/tools/rag_tool.py`; `chroma_db/` holds 19 passages; model all-MiniLM-L6-v2 |
| Neo4j | PASS | `src/tools/graph_tool.py`, `data/graph/sample_graph.cypher`; Neo4j 5.26 container healthy |
| Streamlit, Pytest, Docker Compose | PASS *(updated)* | `app.py`; 682 tests; `docker-compose.yml` (Neo4j by default, optional `ollama` profile) |
| No unnecessary frameworks | PASS | extras are `pypdf` (PDF requirement), `python-dotenv`, `joblib`; `numpy`/`pydantic`/`huggingface-hub` are direct imports now listed |

### Mandatory tools (section 3)
| Item | Status | Evidence |
|---|---|---|
| ML: real regression model, evaluation, saved pipeline | PASS | `models/oulad_{early,midterm}.joblib` (pipeline inside); retraining on the real data reproduces `models/oulad_metrics.json` exactly (Phase 7 check); test RMSE 15.32 / 11.82 vs baseline 16.85 / 17.25 |
| ML: predicts "final academic performance" | PARTIAL (approved interpretation) | The target is *Future Assessment Performance* (weighted mean of future TMA/CMA scores), deliberately **not** a final grade; approved in Phase 2; stated in README and in every prediction |
| ML: suitable dataset | PASS | OULAD, real data, 32,593 enrolments; limits in README and `docs/oulad_dataset_inspection.md` |
| ML: independent prediction function, input validation, errors | PASS *(updated)* | `predict_future_assessment`; `tests/test_oulad_ml_tool.py` (24, synthetic data); `tests/test_shipped_models.py` (17, the shipped `.joblib` models, no retraining) |
| RAG: documents, loading, chunking, embeddings, storage, retrieval, source metadata, repeatable ingestion | PASS *(updated)* | `src/tools/rag_loader.py`, `rag_tool.py`; `tests/test_rag_*.py` (73, fake embedder plus one real-embedding test); `tests/test_chroma_rebuild.py` (5, real MiniLM: fresh ingestion, idempotent re-run, persistence, semantic retrieval); re-run of `scripts/ingest_docs.py` added 0 chunks |
| RAG: educational document collection | PASS (sample) | 7 documents in `data/docs/`, labelled sample content, not authoritative |
| Neo4j: model, relationships, Cypher, seeding, structured results, missing entities, DB errors | PASS | `tests/test_graph_tool.py` (140); re-run of `scripts/seed_graph.py` created 0 nodes / 0 relationships; 120 nodes, 247 relationships |
| All three tools work independently | PASS | no import of `langgraph`/`langchain`/`src.agent`/`src.ui` in `src/tools/` (grep); each tool called alone with no agent modules loaded |

### Agent (sections 4-5)
| Item | Status | Evidence |
|---|---|---|
| Typed state, decision node, tool node, routing, clarification, final response, result feedback, iteration counter, structured log | PASS *(updated)* | `src/agent/state.py`, `graph.py`, `final.py`; `tests/test_agent.py` (59), `tests/test_agent_integration.py` (27), `tests/test_agent_reliability.py` (37), `tests/test_grounding.py` (12) |
| LLM decides dynamically; tools not all run for every question | PARTIAL *(updated)* | Code path PASS: no hard-coded sequence; greeting, single-tool, multi-tool and general questions verified with a scripted model. Real model (`qwen2.5:3b`, hand-run): graph, ML, and ML+RAG choices correct; Graph+RAG **not proven**; see section 4 |
| One tool / several tools / none / ask / recover from errors | PASS | `test_ml_only...`, `test_multi_tool...`, `test_greeting...`, `test_missing_information...`, `test_agent_recovers_from_a_tool_error...` |
| Max five decisions, counted in state, incremented per decision | PASS | `test_exactly_five_decisions_then_a_forced_grounded_answer`, `test_sixth_decision_is_blocked_at_node_level`, `test_routing_boundaries`; mutation check (changing `>=` to `>`) makes tests fail |
| Tools chosen in decision 5 still run, then forced finalization | PASS | same test: 5 tool executions, 5 decisions, 1 tool-free composition call |
| No further tool execution after the limit; grounded answer at the limit | PASS | `decide` refuses past 5 without calling the model; forced answer lists what is unresolved |
| Not five fixed calls | PASS | `test_early_termination...` (1 decision), `test_answer_on_the_fifth_decision...` |
| Clarification does not reset the counter; cannot loop | PASS | `test_clarification_is_shown..._resumes_the_same_request` (3 of 5 after a question), `test_clarification_cannot_loop_forever`; observed live in the browser |
| Missing ML inputs asked, early vs midterm respected, no invented values | PASS | `tests/test_agent_integration.py` (real ML tool), `ungrounded_ml_args` guard; mutation check |
| Structured tool output + failures handled | PASS | `{status,data,error}` end to end; unknown tool, bad arguments, crashing tool, Neo4j down, missing collection all become structured results |

### Logging and grounding (section 6)
| Item | Status | Evidence |
|---|---|---|
| Every iteration logged: iteration, action, tool, input, output, status, error (+ timestamp) | PASS | `test_every_decision_and_tool_call_is_logged`, `test_default_logging_writes_to_the_project_log_location` (default `logs/agent_runs.jsonl`) |
| No secrets or unnecessary student data in logs | PASS | `test_log_masks_demographics_and_never_contains_secrets_or_passages`; secret scan of all text files: 0 hits |
| Final answers based on tool results; no fabricated predictions, sources, relationships | PARTIAL *(updated)* | Evidence and Notes are built by code from successful results only; `final.py` also flags a predicted score or a document name in the wording that no tool returned (`tests/test_grounding.py`). The checks are heuristics: other unsupported statements in the model's wording are not detected, and a live run showed such tips (before the checks existed) |
| Predictions clearly distinguished from actual results | PASS | label + scope caveat on every prediction; not-a-final-grade and no-withdrawal notes appended by code |

### Development rules and git (section 7, 10)
| Item | Status | Evidence |
|---|---|---|
| Incremental phases, tests per tool, tests run each phase | PASS | `logs/test_runs/` has a log per phase (phase2 ... phase7) |
| No hardcoded keys/passwords; secrets in env | PASS | scan: the `.env` Neo4j password appears nowhere else; no key-pattern matches; `.env.example` has empty/placeholder values and covers every setting |
| Preserve work; no destructive actions | PASS | nothing deleted; UCI work moved to `archive/uci_ml/` with matching SHA-256 |
| Git | PASS *(updated)* | the project is a git repository published on GitHub (`main`); `.env`, `.venv`, `chroma_db/`, `data/raw/oulad/`, `data/processed/` and `logs/agent_runs.jsonl` are git-ignored; no secrets in tracked files (scanned) |

### Deliverables (section 11)
| # | Deliverable | Status | Evidence |
|---|---|---|---|
| 1 | Source code | PASS | `src/`, `scripts/`, `app.py` |
| 2-4 | Independent ML, ChromaDB, Neo4j tools | PASS | above |
| 5 | Working LangGraph agent | PASS (scripted model) *(updated)* | live model partly tested with `qwen2.5:3b` (section 4) |
| 6 | Saved ML model | PASS | `models/oulad_early.joblib`, `oulad_midterm.joblib` (1.5 MB each) |
| 7 | Persistent vector database | PASS (rebuilt, not committed) *(updated)* | `chroma_db/` (7 documents, 19 passages) is git-ignored; a fresh clone rebuilds it with `scripts/ingest_docs.py` (downloads the 87 MB embedding model once); `tests/test_chroma_rebuild.py` proves the rebuild |
| 8 | Neo4j setup and seed scripts | PASS | `docker-compose.yml`, `scripts/seed_graph.py`, `data/graph/sample_graph.cypher` |
| 9 | Simple working UI | PASS | `app.py`; 76 UI tests (53 logic + 23 app); real server started and exercised in the browser |
| 10 | Unit and integration tests | PASS *(updated)* | 682 tests; real, mixed, simulated and offline tests are counted separately at the end of every run |
| 11 | Test execution logs | PASS *(updated)* | `logs/test_runs/` (one log per phase, latest `phase13_categories_pytest.log`); a real-run sample execution log is in `logs/samples/` |
| 12 | Complete README | PASS | corrected in this phase (setup from clean checkout, dataset download, offline note) |
| 13 | Architecture diagram | PASS *(updated)* | `docs/architecture.md` (Mermaid), rewritten to show the retry loop, `retry_count`, the five-decision budget and the clarification paths; `tests/test_architecture_doc.py` checks it against the compiled graph |

## 2. Defects found and fixed in this phase
1. **Missing deliverable:** no architecture diagram -> `docs/architecture.md`.
2. **Unreproducible dependencies:** `requirements.txt` had no versions and omitted `numpy`, `pydantic`, `huggingface-hub` -> pinned all 17 direct dependencies; added `requirements-lock.txt` (139 packages, full freeze). `pip check`: no broken requirements.
3. **README inaccuracies:** stale status and setup steps, no OULAD download commands, and a wrong claim that no network access is needed after the first model download (the loader still contacts the Hugging Face Hub unless `HF_HUB_OFFLINE=1`; verified offline) -> corrected. The download command was verified (ranged GET returned `206` with the zip signature; MD5 and extraction steps verified on the saved zip).
4. **Verification gap:** added 3 tests (UI execution details equal the real agent log, at logic and app level; default logging location).

## 3. Verification performed
- **Tests (Phase 7 snapshot):** 441 passed at the time. **Current:** `python -m pytest -v` -> **682 passed, 0 failed, 0 skipped** with Neo4j running (`logs/test_runs/phase13_categories_pytest.log`).
- **Mutation checks** (earlier phases, still valid): breaking the iteration cap, the invented-input guard, the duplicate-submit guard, the clarification resume and the input lock each made tests fail.
- **Reproducibility:** retraining on the real OULAD data gives identical row counts and metrics.
- **UI (real browser):** the real app starts; shows the missing-API-key error safely (chat disabled); the **Check services** button reports the true state (no key; models found; 7 documents / 19 passages; 120 nodes / 247 relationships); with a scripted agent over the real tools: clarification then continuation (3 of 5 decisions), duplicate submit while working ignored (typed text never sent), execution details match the log, the relationship lines now wrap correctly, **New conversation** restores the welcome screen. Server logs: 0 errors or deprecation warnings.

## 4. Live LLM verification: PARTLY TESTED (Ollama `qwen2.5:3b` only)
The paragraphs below are the original Phase 7 plan, written when no model had been run (no API key was configured). The **current evidence** is in Addenda 2-4 below: six hand-run scenarios with a real local model, plus a sanitized sample log in `logs/samples/`. Anthropic and Gemini remain untested live. The original check list, still useful for those providers (about 10 API calls):
1. Put your key in `.env` (`ANTHROPIC_API_KEY=...`) and restart.
2. `python scripts/chat_agent.py -v`, then ask, and compare with the log `logs/agent_runs.jsonl`:
   - "Hi" -> no tools, 1 decision.
   - "What should I learn before Machine Learning Concepts?" -> only the graph tool.
   - "Predict my performance" -> a question about module and presentation; answer "BBB 2014J" -> ML early scenario; decisions continue (not restart at 1).
   - "I submitted 3 assignments averaging 70 in module AAA, 2013J. How will I do next?" -> ML midterm scenario.
   - "How can I plan my study time, and what should I learn before machine learning?" -> RAG and graph.
3. Check each answer against its Evidence section: every source, path and number must appear in the tool outputs.

**Addendum (after the audit):** Gemini was added as an alternative provider (`LLM_PROVIDER=gemini`, `GOOGLE_API_KEY`); see the README. It is verified offline only (mocked clients, no network). The suite now has 527 tests and is hermetic (`tests/conftest.py`): a real `.env` selecting Gemini once leaked into 7 tests, one of which sent a real request, so settings are now pinned and non-local network connections are blocked for every test. The manual live checks above apply to **each** provider and are still NOT TESTED for both.

**Addendum 2 (Ollama):** the default provider is now a local Ollama model (`qwen2.5:3b`, optional Docker service, no API key). Real tool calling was exercised once against the live model (see the README, "Measured with a real qwen2.5:3b"): simple tool choices were correct, but a 3B model was unreliable on argument details, retries, `ask_user` and multi-tool plans. The suite has 604 tests and never calls a model.

**Addendum 3 (reliability tuning for qwen2.5:3b; live results, reported as they happened):** prompt and schema changes only (required arguments and valid examples in the tool descriptions, structured `invalid_arguments` errors, at most 2 counted retry nudges, a prose-clarification fallback, a two-part-question example). Files: `src/agent/tools.py`, `graph.py`, `state.py`, `prompts.py`, `tests/test_agent_reliability.py`, plus two scripted replies added to existing tests whose scripts the retry nudge legitimately changed.

*Mocked tests (scripted model, real schemas, graph and limits):* retry accounting, the five-decision cap with always-failing calls, the retry budget of 2, validation before execution, nudge text excluded from grounding, clarification resuming the same run with the counter kept, and Graph+RAG / ML+RAG in one decision. Nine deliberate breakages of the new code were each caught by a test. These prove the logic, **not** the model's behaviour. Full suite after all changes: **641 passed, 0 failed** (10 min 24 s; log `logs/test_runs/phase11_reliability_pytest.log`).

*Live tests (real `qwen2.5:3b`; real ML tool and real Neo4j; the document search was a **canned stand-in** (`rag_ok`), not the embedding pipeline, to avoid loading PyTorch on 8 GB):*

| Scenario | Result |
|---|---|
| A. Valid Neo4j query | PASSED: `query_type=prerequisites`, grounded answer |
| B. Invalid args then correction | PASSED with an **injected** invalid first call (the model did not make that mistake itself in this run); one nudge, correct retry, 4 decisions, failure listed in Notes |
| C. Missing student info | PASSED on run 2, **via the prose fallback**; run 1 FAILED (the model's question ended with a period, the fallback required a question mark; fixed) |
| D. Clarification resumes same workflow | PASSED in run 1 (same run id, decisions 1 to 3, correct prediction); in later runs the resume and the prediction call worked but the final decision timed out |
| E. Graph + RAG | **UNPROVEN.** Run 1: only the graph tool was called and study tips came from the model's own knowledge (ungrounded). After adding a worked example to the prompt, two reruns timed out (600 s) before any decision, so the effect of the change is unknown |
| F. ML + RAG | PASSED: both tools in one decision, grounded answer |

*Findings:* native `ask_user` selection by the 3B model is unreliable (every live clarification came from the prose fallback). The model can skip a needed second tool. *Performance:* CPU only; decisions took about 10 s to 10 min and a full answer 3 to 10 min; with about 0.7 GB of RAM free (Docker, Neo4j, Ollama and Streamlit together on an 8 GB machine) generation dropped to 0.16 to 0.3 tokens/s and requests timed out. Timeouts are reported to the student as a language-model failure, never as a fabricated answer. Anthropic and Gemini remain untested live.

**Addendum 4 (completion sprint after the strict rubric audit):** each gap from the audit was closed or recorded as open.

| Gap from the audit | What was done | Evidence |
|---|---|---|
| Architecture diagram out of date | Rewrote the workflow diagram and text: retry self-loop, `retry_count`, five-decision budget (what a decision is, retries consume the same budget), prose-clarification fallback, same-run resumption, evidence filtering | `docs/architecture.md` sections 2-4; `tests/test_architecture_doc.py` compares the doc with the compiled graph, the state fields and the constants |
| No execution-log deliverable | Committed 22 real log entries from four runs of `qwen2.5:3b` (A, B, D, F), sanitized, with the injected first call (B) and the canned document search (F) labelled | `logs/samples/` and `logs/samples/README.md`; `tests/test_sample_log.py` |
| Shipped models never tested | Tests load `models/oulad_early.joblib` and `oulad_midterm.joblib`, build inputs from the saved metadata, predict, check structure and the 0-100 range and invalid input, and forbid retraining | `tests/test_shipped_models.py` |
| ChromaDB not reproducible from a clone | Documented the rebuild (`scripts/ingest_docs.py`, model download about 87 MB, 7 documents / 19 chunks, idempotent) and added a real-embedding test: fresh ingestion, idempotent re-run, persistence, semantic retrieval with no shared keywords. `chroma_db/` stays git-ignored (it is rebuilt, not committed) | README "Initialize ChromaDB"; `tests/test_chroma_rebuild.py` |
| Real and simulated tests not distinguished | `real` / `simulated` markers, a per-category count at the end of every run, module docstrings, a README table; a red warning with exact commands when Neo4j is down (those tests are then reported as skipped, never silently) | `pytest.ini`, `tests/conftest.py` |
| Answer wording could add unsupported content | `final.py` now also: says when no tool result backs the answer, labels the rest as the assistant's own wording, and flags a "N out of 100" score and a document name in the wording that no successful tool result (or student message) contains; the prompts ask the model to label general advice. These are heuristics on the wording, not proof of correctness | `src/agent/final.py`, `src/agent/prompts.py`; `tests/test_grounding.py` |

**Final run:** 682 passed, 0 failed, 0 skipped with Neo4j running (2 min 40 s; `logs/test_runs/phase13_categories_pytest.log`; the earlier `phase12` log, which labelled categories more loosely, is kept). Corrected categories: **71 real** (17 shipped-model, 5 real-embedding Chroma, 49 that use the live Neo4j database), **258 simulated** (scripted LLM or mocked provider clients), **97 mixed** (real tool code on synthetic data, a fake embedder or a scripted LLM, including the real-Neo4j agent integration tests), **91 offline** (graph-tool validation and error paths that need no service; not live evidence), 165 other (UI, documents, logs, configuration). 41 tests are new in this sprint. An earlier report counted all 140 graph tests as real; only the 49 database-backed ones are.

**Not done, on purpose:** no new live LLM run. On the 8 GB machine only about 1 GB of RAM was free before Docker was started, and the earlier live runs timed out; starting Ollama as well would have risked the same. The Graph + RAG scenario therefore remains **unverified**, and nothing in this addendum claims it passed. Everything about real-LLM behaviour in this document still refers to the 2026-12-02/03 runs.

**Still open:** the document search through the agent has never run with real embeddings against a real LLM (only the tool alone does, in `test_chroma_rebuild.py`); `ask_user` is not selected natively by `qwen2.5:3b`; Anthropic and Gemini are untested live; a clean-machine install was not performed; the grounding checks catch only the two kinds of specifics named above.

## 5. Remaining limitations
- Live model behaviour was checked only for Ollama `qwen2.5:3b` and only partly (Addendum 3: Graph+RAG unproven, `ask_user` unreliable, very slow on 8 GB); mitigations are code-level (evidence and caveats appended by code, invented-input guard, hard iteration cap).
- Prediction quality is modest: early R2 0.17, midterm R2 0.53, one split, OULAD 2013-14 only; predictions are conditional on the student continuing.
- Knowledge graph and study documents are small sample content.
- A clean-machine install was not run (it would download several GB, mainly PyTorch); instead `pip check`, an import-vs-requirements scan and a documented, partly verified command sequence were used.
- First page load of the app takes about 10-20 s (library imports); the first RAG search loads the embedding model (about 10-30 s).
- Commands are written for Windows PowerShell; other shells not tested. No authentication; conversation memory is in-process only.
- The project is a git repository published on GitHub; `chroma_db/`, `data/raw/`, `data/processed/`, `.env` and `logs/agent_runs.jsonl` are git-ignored on purpose.
