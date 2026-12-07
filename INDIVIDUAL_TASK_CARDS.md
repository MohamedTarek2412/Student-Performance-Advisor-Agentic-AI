# Individual task cards - Student Performance Advisor (SPA)

Each card is written to be sent on its own. Names of the members and of the team lead were **not provided**: fill in the
`Assignee` line. Paths are relative to the project root; commands are for Windows PowerShell from the project root.
The files and zones named in a card are defined in `TEAM_FILE_OWNERSHIP.md`; the contracts and the order of integration are in
`TEAM_INTEGRATION_PLAN.md`. Hour estimates are estimates, not measurements.

## Rules that apply to every card
1. Edit **only** the files and zones your card names. If you need a change elsewhere, ask the owner with the exact change.
2. Never weaken, skip or delete a test to make it pass. A mocked or scripted test is **not** proof of live model behaviour; say which kind of test you ran.
3. Never run `docker compose down -v`. Never delete `chroma_db/`, `models/` or the Neo4j volume. Never read, print, paste or commit `.env`.
4. Live model runs: one at a time, only when you have free RAM, after telling the team.
5. Before you ask for review: update from the integration branch, run your test files, and write in the pull request which tests you ran and their exact result.
6. Anything unclear in the code is reported as "unknown", not guessed.
7. Commands: `.\.venv\Scripts\python.exe -m pytest <files> -q`. Tests that need Neo4j are reported as **skipped** (with a red warning) when it is down; start it with `docker compose up -d` and wait until `docker compose ps` shows it healthy.

---------------------------------------------------------------------------------------------------------------------

## Card 1 - Machine learning & prediction

**Assignee:** `NOT PROVIDED` (Member 1)   **Estimate:** 30 h   **Difficulty:** medium-high

**Goal.** Be able to prove and explain that the prediction tool is correct, honest about what it does not know, and reproducible.

**What you build or modify**
1. **Reproduction** (research, 6-8 h): download the OULAD data as described in the README (about 450 MB into `data/raw/oulad/`, ignored by git), run `.\.venv\Scripts\python.exe scripts/train_oulad_model.py` **into a temporary folder** (use `MODEL_DIR`; do not overwrite `models/`) and compare the metrics with `models/oulad_metrics.json`. Write the outcome in a new file `docs/model_card.md` (new file, yours). If the metrics differ, report it; do not replace `models/` without the team lead.
2. **Sensitivity table** (research, 4-6 h): with the shipped early model, compare predictions for the same students with and without each optional field (gender, age band, region, highest education, IMD band, disability, previous attempts, studied credits, registration date). Put the table in `docs/model_card.md`. This documents how much the silently-imputed fields matter.
3. **Contract tests** (3-4 h) in `tests/test_shipped_models.py`: every category value stored in the bundle (`bundle["categories"]`) is accepted; every limit in `NUM_RANGES` is enforced at both ends; every error code listed in the contract (`invalid_input`, `missing_fields`, `unknown_fields`, `invalid_values`, `model_not_trained`, `prediction_failed`) is produced by a test.
4. **Prediction wording and schema** (2-3 h): review `PredictArgs` and the ML closure `ml()` in `src/agent/tools.py` (your zone) so the field descriptions match what `_validate` accepts (codes `M`/`F`, `Y`/`N`, exact region strings). Ask M4 to adjust the ML sentence in `src/agent/prompts.py` if the wording is wrong; do not edit that file.
5. **Evidence lines** (1-2 h): check, in the ML branch of `evidence_lines` and the ML block of `note_lines` in `src/agent/final.py` (your zone), that what the student sees (prediction, inputs used, fields filled in, caveats) matches the tool result.
6. **README ML section** (2 h): headings `## ML tool` ... `### Archived: UCI implementation` in `README.md`: correct and current.

**Files you own:** `src/tools/oulad_data.py`, `src/tools/oulad_ml_tool.py`, `scripts/train_oulad_model.py`, `models/*`, `docs/oulad_dataset_inspection.md`, `archive/uci_ml/*` (frozen), `tests/test_oulad_data.py`, `tests/test_oulad_ml_tool.py`, `tests/test_shipped_models.py`, `tests/test_architecture.py`, `tests/oulad_fixtures.py`, new `docs/model_card.md`.
**Zones you may edit in shared files:** `src/agent/tools.py` (`PredictArgs`, `ml()`, `ungrounded_ml_args`), `src/agent/final.py` (ML evidence and notes), `README.md` (your headings), `tests/test_agent_integration.py` (the six ML test functions listed in the ownership file).
**You must not touch:** `src/agent/graph.py`, `src/agent/state.py`, `src/agent/prompts.py`, `src/agent/llm.py`, `src/tools/rag_*.py`, `src/tools/graph_tool.py`, `src/ui/*`, `app.py`, `docker-compose.yml`, `models/*` (unless the team lead approves a replacement), `src/schemas.py`, `CLAUDE.md`.

**Inputs you receive:** the OULAD download (you obtain it); the contract table from M5; wording feedback from M4; span names from M6 (`ml.model_load`, `ml.predict` already exist).
**Outputs you provide:** `docs/model_card.md` (target, data, split, leakage rules, metrics, reproduction result, sensitivity table, limits); extended tests; ML README section; confirmation to M5 that the ML part of the contract table is correct.

**Tests you must pass:** `.\.venv\Scripts\python.exe -m pytest tests/test_oulad_data.py tests/test_oulad_ml_tool.py tests/test_shipped_models.py tests/test_architecture.py -q` and, after any change in `tools.py` or `final.py`, `tests/test_agent.py tests/test_grounding.py tests/test_agent_integration.py`.
**Integration:** `build_tools()` in `src/agent/tools.py` calls `predict_future_assessment`; `src/agent/final.py` reads the result keys. If you add or rename a result key, tell M5 and M4 first (rule 5 in the integration plan).
**Definition of done:** reproduction result and sensitivity table written; new contract tests pass; README section current; you can explain without notes: why the target is not a final grade or a dropout prediction, how leakage is prevented, the student-level split, why early R² is only 0.17 (midterm 0.53), and what the pipeline does with a missing optional field.
**Not in scope:** feature importance or per-prediction explanation (not in the code; needs team approval first).

---------------------------------------------------------------------------------------------------------------------

## Card 2 - RAG & document retrieval

**Assignee:** `NOT PROVIDED` (Member 2)   **Estimate:** 30 h   **Difficulty:** medium

**Goal.** Make retrieval measurable and defensible: know when the knowledge base answers a question and when it does not.

**What you build or modify**
1. **Calibration set** (8-10 h): extend the labelled queries in `tests/test_rag_relevance.py` (`COVERED`, `NOT_COVERED`; today 18 + 18) to about 80-100, including paraphrases, short keyword queries, and borderline questions. Re-measure with the real model. Check that `CALIBRATED_MIN_SIMILARITY` (0.36 in `src/tools/rag_tool.py`) still separates the sets; report the margin (today 0.057). Change the value only if the data say so and record why.
2. **Chunk-size study** (6-8 h): compare chunk sizes 400 / 800 / 1200 characters (`CHUNK_SIZE`, `CHUNK_OVERLAP` settings) on hit rate at k = 1 and k = 3 using a **temporary** Chroma path and collection name (never your real `chroma_db/`). Write the table in a new file `docs/retrieval_report.md` (new, yours).
3. **Corpus decision** (2-3 h): the 7 documents in `data/docs/` are sample content. Propose, with the source of each, whether more are needed. Nothing is added to `data/docs/` without the team lead's approval; an added document must be re-ingested and the threshold re-checked.
4. **Timing** (2 h): with the spans `embedding.generate`, `chroma.open_collection`, `chroma.retrieve` (already emitted by `rag_tool.py`), measure cold (first call loads the embedding model) and warm search time on the real index; put the numbers in `docs/retrieval_report.md` and send them to M6.
5. **Query phrasing** (2 h): collect 10 real questions and the search queries the model produced (from `logs/agent_runs.jsonl` of a live session, or from M4's scenario sheet); send M4 any systematic problem (for example keyword-style queries that score low).
6. **Evidence excerpts** (1-2 h): check `_snippet`, `_supports` and the RAG branch of `evidence_lines` in `src/agent/final.py` (your zone) against real results.
7. **README RAG section** (2 h): headings `## RAG tool` ... `### Limitations` and `### Initialize ChromaDB` (inside `## Operating guide`).

**Files you own:** `src/tools/rag_loader.py`, `src/tools/rag_tool.py`, `scripts/ingest_docs.py`, `data/docs/*` (7 files), `tests/test_rag_loader.py`, `tests/test_rag_tool.py`, `tests/test_rag_relevance.py`, `tests/test_chroma_rebuild.py`, `tests/rag_helpers.py`, new `docs/retrieval_report.md`.
**Zones you may edit in shared files:** `src/agent/tools.py` (`SearchArgs`, `rag()`), `src/agent/final.py` (RAG evidence and notes), `README.md` (your headings), `tests/test_agent_integration.py` (the two RAG test functions).
**You must not touch:** `src/agent/graph.py`, `state.py`, `prompts.py`, `llm.py`, `src/tools/oulad_*.py`, `src/tools/graph_tool.py`, `src/ui/*`, `app.py`, `docker-compose.yml`, `src/schemas.py`, `CLAUDE.md`, the real `chroma_db/` (rebuild only with `scripts/ingest_docs.py`).

**Inputs you receive:** the embedding model (downloaded on first ingestion, about 87 MB); contract table from M5; query samples from M4/M6.
**Outputs you provide:** extended calibration tests; `docs/retrieval_report.md` (method, margin, chunk-size table, timing, corpus proposal); README RAG section; confirmation to M5 of the RAG part of the contract table.

**Tests you must pass:** `.\.venv\Scripts\python.exe -m pytest tests/test_rag_loader.py tests/test_rag_tool.py tests/test_rag_relevance.py tests/test_chroma_rebuild.py -q` (the two real-model files **fail with instructions**, not skip, if the embedding model is not cached: run `scripts/ingest_docs.py` once with internet access). After any change in `tools.py`/`final.py`: `tests/test_agent.py tests/test_grounding.py tests/test_agent_integration.py`.
**Integration:** `rag()` in `build_tools` calls `search_knowledge_base`; `final.py` reads `results[...]`, `sufficient`, `best_similarity`, `min_similarity`; `src/ui/logic.py::_warm_embedder` calls `default_embedder()`. Tell M5 and M4 before changing any returned key.
**Definition of done:** calibration set of at least 80 queries with the margin reported; chunk-size and timing tables written; README section current; tests green; you can explain without notes: embeddings, cosine distance vs similarity (`1 - distance`), chunking and overlap, persistence and idempotent ingestion, why a search returns irrelevant passages and how the threshold is chosen and where it can fail.

---------------------------------------------------------------------------------------------------------------------

## Card 3 - Knowledge graph & Neo4j

**Assignee:** `NOT PROVIDED` (Member 3)   **Estimate:** 31 h   **Difficulty:** medium-high

**Goal.** Own the graph model and every Cypher query: correct, explainable, and fast enough.

**What you build or modify**
1. **Query profiling** (5-6 h): run `PROFILE` (in Neo4j Browser at http://localhost:7474 or via Python) for `Q_PREREQUISITES`, `Q_DEPENDENTS`, `Q_RELATED`, `Q_RESOURCES`, `Q_SUBJECT_TOPICS`, `Q_DIRECT_PREREQUISITES` and `Q_RESOLVE` in `src/tools/graph_tool.py`. Record db hits and time in a new file `docs/graph_report.md` (new, yours). Add an index only if a profile justifies it; the five uniqueness constraints in `data/graph/sample_graph.cypher` stay.
2. **Topic matching** (5-6 h): evaluate `_resolve` and its `difflib` suggestions on a list of 30 realistic names (typos, plurals, subjects instead of topics, vague words such as "Mathematics"). Report what happens for each; propose improvements. If code changes are needed in `_unknown_topic_question` (`src/agent/graph.py`), send M4 the exact change; you do not edit that file.
3. **Fresh-volume reproduction** (3-4 h): in a **throw-away** compose project (`docker compose -p spa_check ...`, with a different volume name), start Neo4j empty, run `scripts/seed_graph.py` against it, and check the counts (120 nodes, 247 relationships, namespace `edu_sample`). Then remove only that throw-away project's own volume. Never touch the real `neo4j_data` volume. Note the outcome in `docs/graph_report.md`.
4. **Content integrity** (3 h): check PREREQUISITE_OF for cycles and orphan topics (the integrity check in `initialize_graph` already counts them), resource levels and ranks, difficulty consistency. Propose extensions only as a written proposal.
5. **Plan support for Graph+RAG** (2-3 h): decide which graph calls a "learning plan" needs (topics of a subject with direct prerequisites, resources per topic) and send M4 the recommended sequence.
6. **Adapter review** (2-3 h): in `src/agent/tools.py` (your zone) check `GraphArgs`, `graph()` / `graph_query()`, `with_prerequisite_edges` and the `wrong_query_type` branch against the real data; check `_graph_line` in `src/agent/final.py`.
7. **README graph section + schema diagram** (3 h): headings `## Graph tool` ... `### Limitations`; add a schema diagram (Mermaid) to the same section.

**Files you own:** `src/tools/graph_tool.py`, `data/graph/sample_graph.cypher`, `scripts/seed_graph.py`, `tests/test_graph_tool.py`, new `docs/graph_report.md`.
**Zones you may edit in shared files:** `src/agent/tools.py` (`GraphArgs`, `graph()`, `graph_query()`, `with_prerequisite_edges`, `MAX_EDGE_TOPICS`, `TOPIC_QUERIES`, `GRAPH_QUERY_TYPES`), `src/agent/final.py` (`_graph_line`), `README.md` (your headings), `tests/test_agent_integration.py` (your seven graph test functions), request-only: `docker-compose.yml` (`neo4j` service), `src/agent/graph.py::_unknown_topic_question`.
**You must not touch:** `src/agent/graph.py` (request M4), `state.py`, `prompts.py`, `llm.py`, `src/tools/oulad_*.py`, `src/tools/rag_*.py`, `src/ui/*`, `app.py`, the real Neo4j volume, `models/*`, `CLAUDE.md`.

**Inputs you receive:** a running Neo4j (`docker compose up -d`; password from your own `.env`, which you never share); contract table from M5; query samples from M4.
**Outputs you provide:** `docs/graph_report.md` (profile table, matching evaluation, reproduction result, integrity findings, plan-query proposal); schema diagram and README section; confirmation to M5 of the graph part of the contract table.

**Tests you must pass:** `.\.venv\Scripts\python.exe -m pytest tests/test_graph_tool.py -q` with Neo4j up (the 49 database-backed cases must **run**, not skip), then `tests/test_agent_integration.py tests/test_agent.py tests/test_grounding.py` after any adapter change.
**Integration:** `build_tools` calls your functions; `scripts/seed_graph.py` and `src/ui/logic.py` (`_warm_neo4j`, `service_status`) call `initialize_graph` / `check_connection` / `get_driver`. Your result keys (`prerequisites`, `topics`, `scope`, `prerequisite_edges`, `suggestions`, ...) are read by `final.py` and `summarize_output`; announce changes first.
**Definition of done:** reports written; all graph tests pass with the database running; README section and diagram current; you can explain without notes: the graph schema and why a graph suits prerequisites, how the shortest prerequisite path is selected, why queries are parameterised and the model never sends Cypher, MERGE and idempotent seeding, namespaces, and why "Python programming" (a Subject) needed `topics_covered`.

---------------------------------------------------------------------------------------------------------------------

## Card 4 - Agent, LangGraph & decision quality

**Assignee:** `NOT PROVIDED` (Member 4)   **Estimate:** 32 h   **Difficulty:** high

**Goal.** Own the workflow and show, with evidence, how it behaves with the real local model - including where it fails.

**What you build or modify**
1. **Scenario set** (6-8 h): create `docs/agent_scenarios.md` (new, yours) with fixed scenarios and a recording sheet (question, expected tools, actual tools, decisions used, retries, pass/fail, seconds from `AgentResult.timing_summary`, notes): one-tool cases for each tool, ML+RAG, Graph+RAG, missing information then continuation, invalid input, tool failure, ambiguous topic ("Mathematics"), subject query ("Python programming"), greeting. Do **not** tune prompts to individual demo questions.
2. **Live verification** (8-10 h, with M6): run the set against the real model, **one request at a time**, and record honest results. Specifically verify what exists only in scripted tests today: the constant system prompt with the trailing decision note (`decision_note` in `src/agent/prompts.py`), the unknown-topic question, the "short answer" rule, the optional-field wording. Send failures to the owner of the failing layer.
3. **Heuristic review** (4-5 h): examine `_retry_note`, `_is_prose_clarification`, `_unknown_topic_question` and `PREDICTION_REQUEST` / `ASKING_FOR_INFO` / `PRESENTATION_GIVEN` in `src/agent/graph.py` for false positives and misses; add tests in `tests/test_agent_reliability.py` for each case found.
4. **Thread safety of parallel tools** (3-4 h): `_run_calls` in `src/agent/graph.py` runs the tools of one decision in threads. Write a test or a written note covering two simultaneous searches (shared embedder) and graph+RAG together; do not assume.
5. **Prompt wording requests** (2 h): collect requests from M1/M2/M3 for their tool lines and apply them in `src/agent/prompts.py` after checking `tests/test_agent.py::test_system_prompt_states_the_rules` and `tests/test_agent_reliability.py::test_prompt_examples_are_valid_calls`.
6. **Architecture document** (3-4 h): keep `docs/architecture.md` equal to the code; merge M5's and M6's sections; `tests/test_architecture_doc.py` must pass. Prepare your explanation of why LangGraph and this routing.
7. **README agent sections** (2 h): your headings listed in the ownership file.

**Files you own:** `src/agent/graph.py`, `src/agent/state.py`, `src/agent/prompts.py`, `src/agent/cli.py`, `src/agent/__init__.py`, `scripts/chat_agent.py`, `docs/architecture.md`, `tests/test_agent.py`, `tests/test_agent_reliability.py`, `tests/test_architecture_doc.py`, `tests/agent_helpers.py` (shared, additive only), new `docs/agent_scenarios.md`.
**Zones you may edit in shared files:** `README.md` (your headings), `tests/test_agent_integration.py` (the nine `test_cli_*` functions).
**You must not touch:** `src/agent/tools.py`, `final.py`, `llm.py`, `src/config.py`, `src/schemas.py`, any `src/tools/*.py`, `src/ui/*`, `app.py`, `docker-compose.yml`, `models/*`, `data/*`, `CLAUDE.md`. The five-decision limit (`MAX_ITERATIONS = 5`) must never be changed.

**Inputs you receive:** tool result keys and error codes from M1-M3 (contract table by M5); live-run support and timings from M6; query-sequence advice from M3 and phrasing feedback from M2.
**Outputs you provide:** `docs/agent_scenarios.md` with live results; heuristic review and tests; thread-safety test or note; current architecture document; README agent sections; the stable `AdvisorAgent` / `AgentResult` contract for M6.

**Tests you must pass:** `.\.venv\Scripts\python.exe -m pytest tests/test_agent.py tests/test_agent_reliability.py tests/test_architecture_doc.py -q`; after a change that can affect others also `tests/test_agent_integration.py tests/test_grounding.py tests/test_ui_logic.py tests/test_ui_app.py tests/test_timing_and_performance.py tests/test_ollama_provider.py tests/test_llm_providers.py` (all use `tests/agent_helpers.py` or the agent).
**Integration:** you import `build_tools`, `compact_for_llm`, `error_kind`, `redact_input`, `run_tool`, `summarize_output` (M5), `assemble_final` (M5), `build_default_llm`, `redact_secrets` (M5), `log` helpers (M5), `timing` (M6). Any signature change on their side reaches you through the contract rule.
**Definition of done:** live results table committed with honest pass/fail; no unexplained failing agent test; architecture document and test agree; you can explain without notes: what a decision is, how the budget is enforced (`route_after_tools`, the guard in `_decide`), how retries count, how clarification resumes with the counter kept, what is guaranteed by code (limit, evidence) and what depends on the model (tool choice, wording), and the limits of the live evidence.

---------------------------------------------------------------------------------------------------------------------

## Card 5 - Backend, integration & reliability

**Assignee:** `NOT PROVIDED` (Member 5)   **Estimate:** 33 h   **Difficulty:** high

**Goal.** Make the joins between tools, agent and model explicit, validated and reproducible.

**What you build or modify**
1. **Contract table** (5-6 h): create `docs/contracts.md` (new, yours): for each tool, the input schema (from `PredictArgs`, `SearchArgs`, `GraphArgs`, `AskArgs`), the output keys read downstream, and every error code with its class (retryable / ask the student / final), checked against `CORRECTABLE_ERRORS`, `ASK_ERRORS` and `error_kind` in `src/agent/tools.py`. M1, M2, M3 confirm their parts. Add a test (new, in `tests/test_grounding.py` or `tests/test_foundation.py`) that fails when a documented error code or key disappears from the code.
2. **Configuration** (3 h): add `OLLAMA_KEEP_ALIVE` and `RAG_MIN_SIMILARITY` (already read in `src/config.py`) to `.env.example` and the README configuration table, with meaning and defaults. Do not put real values anywhere.
3. **Fresh-clone installation** (6-8 h, second machine, **never done before**): follow the README exactly: virtual environment, `pip install -r requirements.txt`, `.env` from `.env.example`, `docker compose up -d`, seed, ingest, tests. Write every failure and its fix in a new file `docs/install_report.md` (new, yours) and correct the README `## Setup` instructions.
4. **Grounding review** (3-4 h): list in `docs/contracts.md` what `unsupported_claims` in `src/agent/final.py` can and cannot detect (it checks only scores written as "N out of 100" and document file names); propose a stricter check as a proposal for team approval; do not extend the feature without it.
5. **Dependency and secrets audit** (2-3 h): `requirements-lock.txt` matches `requirements.txt`; no keys in tracked files (search the tracked tree, never `.env`); log redaction still covered (`tests/test_agent.py`, `tests/test_llm_providers.py`).
6. **Provider review** (3-4 h): check `src/agent/llm.py` against the three providers; list which behaviours are tested only with mocked clients (Anthropic, Gemini) and say so in the README.
7. **Integration test upkeep** (3 h): keep `tests/test_agent_integration.py` green with Neo4j up; coordinate the zones with M1, M2, M3.
8. **README setup sections** (2 h): your headings listed in the ownership file.

**Files you own:** `src/agent/tools.py` (shared), `src/agent/final.py` (shared), `src/agent/llm.py`, `src/config.py` (shared), `src/schemas.py` (frozen), `src/logging_utils.py`, `src/__init__.py`, `src/tools/__init__.py`, `docker-compose.yml` (shared), `.env.example`, `requirements.txt`, `requirements-lock.txt`, `.gitignore`, `tests/test_agent_integration.py` (shared), `tests/test_grounding.py`, `tests/test_llm_providers.py`, `tests/test_ollama_provider.py`, `tests/test_foundation.py`, `tests/test_sanity.py`, new `docs/contracts.md`, `docs/install_report.md`.
**Zones you may edit elsewhere:** `tests/conftest.py::_hermetic_llm_settings` (when a setting is added), `README.md` (your headings).
**You must not touch:** `src/agent/graph.py`, `state.py`, `prompts.py` (request M4); the bodies of the zones that M1, M2, M3 own in `tools.py` / `final.py` (ask them); `src/ui/*`, `app.py`, `src/timing.py`, `models/*`, `data/*`, `CLAUDE.md`. Never change `src/schemas.py` without M1+M2+M3+M4 agreement and team-lead approval.

**Inputs you receive:** schema and result-key confirmations from M1-M3; consumer feedback from M4; README requests from M6.
**Outputs you provide:** `docs/contracts.md` (+ a test guarding it), configuration docs, `docs/install_report.md`, a verified README setup, reviews of the zone pull requests in `tools.py` / `final.py` (24 h turnaround), green integration tests.

**Tests you must pass:** `.\.venv\Scripts\python.exe -m pytest tests/test_grounding.py tests/test_llm_providers.py tests/test_ollama_provider.py tests/test_foundation.py tests/test_sanity.py tests/test_agent_integration.py -q` (Neo4j up for the integration file), plus `tests/test_agent.py tests/test_agent_reliability.py` after every change in `tools.py` or `final.py`.
**Integration:** you are the seam: `build_tools` joins the three tools, `run_tool` validates before execution, `compact_for_llm` and `summarize_output` shape what the model and the log see, `assemble_final` builds Evidence and Notes, `build_default_llm` builds the model. Every other member's work reaches the agent through your files.
**Definition of done:** contract table and guarding test merged; a clean setup succeeds on a second machine following the README; no unexplained failing test in your files; you can explain without notes: how a bad argument is stopped before any tool runs, the error taxonomy and retry classes, why failed results never become evidence, what the grounding check cannot detect, and how the Ollama request is built (`num_ctx`, `num_predict`, `keep_alive`, timeout).

---------------------------------------------------------------------------------------------------------------------

## Card 6 - Frontend, testing & performance

**Assignee:** `NOT PROVIDED` (Member 6)   **Estimate:** 30 h   **Difficulty:** medium

**Goal.** Show that the application works for a user, measure how fast it is, and assemble the evidence and documents.

**What you build or modify**
1. **Baseline** (1-2 h): with Neo4j running, `.\.venv\Scripts\python.exe -m pytest -v > logs\test_runs\<new name>.log` (a **new** file name; never overwrite an old log) and report the result. The whole-suite status after the latest changes is UNKNOWN until you do this.
2. **Live battery and performance report** (8-10 h, with M4): measure cold start (model unloaded) and warm requests for the scenario set, one request at a time, three repetitions where practical; use `AgentResult.timing_summary` and the Ollama numbers in the `llm.decision` span. Write `docs/performance.md` (new, yours; it is already referenced by `docs/architecture.md` and two tests) with before/after tables, medians, and the hardware explanation (measured: about 3-7 generated tokens per second on the laptop CPU). If a target time is unreachable, show why from the numbers.
3. **Spans on a live request** (2 h): confirm that RAG (`embedding.generate`, `chroma.*`) and ML (`ml.model_load`, `ml.predict`) spans appear in `logs/agent_timings.jsonl` after a real request (only the Neo4j spans have been observed live).
4. **Browser tests** (5-6 h): start the app (`.\.venv\Scripts\python.exe -m streamlit run app.py`), test two browser sessions (separate conversations), duplicate submit while answering, clarification input and reply, service check, "New conversation", prewarm behaviour on the first request; keep screenshots in your notes. Report defects to the owner of the failing layer; fix only `app.py` / `src/ui/logic.py`.
5. **Test infrastructure** (3 h): make sure the end-of-run category block is right for new test files (edit the module lists in `tests/conftest.py`); keep the Neo4j-down warning intact.
6. **Documentation merge** (5-6 h): merge the members' README sections, test every command on Windows PowerShell before it stays, update `docs/final_audit.md` with the results of steps 1-4, prepare the submission pack and checklist.
7. **Evidence hygiene** (1 h): `logs/test_runs/*` and `logs/samples/*` stay unchanged; add new files only.

**Files you own:** `app.py`, `src/ui/__init__.py`, `src/ui/logic.py`, `src/timing.py`, `pytest.ini`, `tests/__init__.py`, `tests/conftest.py` (shared), `tests/test_ui_app.py`, `tests/test_ui_logic.py`, `tests/test_timing_and_performance.py`, `tests/test_hermetic.py`, `tests/test_sample_log.py`, `README.md` (shared, merge owner), `docs/final_audit.md`, new `docs/performance.md`, `logs/samples/*`, `logs/test_runs/*` (append-only), the `TEAM_*.md`, `INDIVIDUAL_TASK_CARDS.md` and `AUDIT_PROGRESS_RECOVERY.md` documents.
**Zones you may edit elsewhere:** `docs/architecture.md` sections `## 3b` and `## 5`.
**You must not touch:** the tools (`src/tools/*`), `src/agent/*` (request the owner), `docker-compose.yml`, `models/*`, `data/*`, `src/schemas.py`, `CLAUDE.md`; never edit or delete existing logs; never change the span field names without telling every member.

**Inputs you receive:** README sections from everyone; the scenario set from M4; configuration docs from M5; tool timings from M1-M3.
**Outputs you provide:** the full-suite log; `docs/performance.md`; browser-test notes; merged and verified README; updated final audit; the submission pack.

**Tests you must pass:** `.\.venv\Scripts\python.exe -m pytest tests/test_ui_app.py tests/test_ui_logic.py tests/test_timing_and_performance.py tests/test_hermetic.py tests/test_sample_log.py -q`, then the full suite (step 1).
**Integration:** the UI calls `AdvisorAgent` and reads `AgentResult` (contract owned by M4); `timing.span` / `timing.record` are called by every tool and by `graph.py`; `ensure_agent(..., prewarm=True)` starts the once-per-process warm-up (ML models, Neo4j driver, embedding model, language model).
**Definition of done:** full-suite result recorded and explained; `docs/performance.md` based on measured numbers (no claim without a measurement); app verified in a browser with two sessions; README commands each tested; you can explain without notes: Streamlit reruns and `session_state`, why input is queued then processed, what each span measures, why the 5-15 s targets are not reachable with this model on this CPU, and which results are live evidence and which are scripted.
