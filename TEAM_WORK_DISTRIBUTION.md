# Team work distribution (6 members) - Student Performance Advisor

Basis: the repository as it is today (branch `perf-reliability-audit`, working tree with uncommitted changes), the test suite
(about 680 tests in 23 files; the last full run before the latest edits was 682 passed, the whole-suite status after the
last edits is **unknown** - see `AUDIT_PROGRESS_RECOVERY.md`), and the code itself. Sizes below are measured line counts.
Anything I could not establish from the repository is marked **UNKNOWN**; those items need a team decision, not a guess.

This is a planning document only. No code, test, configuration, database or existing document was changed to write it.
Hours are my **estimates of the remaining work plus preparation to defend it**, not measurements. "Member 1..6" are
placeholders; assign names at the first meeting.

---------------------------------------------------------------------------------------------------------------------

## 1. What the project actually is (from the code)

A student asks a question in a Streamlit chat. A LangGraph agent (`decide` -> `execute_tools` -> `clarify` / `finalize`)
lets a local language model (Ollama `qwen2.5:3b`; Anthropic and Gemini optional) choose among three independent tools and
`ask_user`, at most **five decisions** per request. Every tool returns the same envelope `{status, data, error}`
(`src/schemas.py`). The final answer is the model's wording plus code-built **Evidence** and **Notes** sections.

| Area | Real implementation | Lines (measured) | Tests (functions) |
|---|---|---|---|
| ML tool | `src/tools/oulad_data.py` (dataset, leakage rules, split), `oulad_ml_tool.py` (training, prediction, validation, imputation note, model cache), `scripts/train_oulad_model.py`, `models/*.joblib` | 256 + 346 + 15 | `test_oulad_data` 23, `test_oulad_ml_tool` 17, `test_shipped_models` 15 |
| RAG tool | `src/tools/rag_loader.py` (load, clean, chunk), `rag_tool.py` (MiniLM embeddings, ChromaDB, relevance threshold), `scripts/ingest_docs.py`, `data/docs/` (7 documents) | 178 + 356 + 33 | `test_rag_loader` 18, `test_rag_tool` 32, `test_rag_relevance` 9, `test_chroma_rebuild` 3 |
| Graph tool | `src/tools/graph_tool.py` (7 query types, one-query edges), `data/graph/sample_graph.cypher` (5 labels, 6 relationship types, 5 constraints, 120 nodes, 247 relationships), `scripts/seed_graph.py` | 599 + 278 + 34 | `test_graph_tool` 60 functions (140 test cases) |
| Agent | `src/agent/graph.py` (workflow, retries, clarification, parallel tools, warm-up), `state.py`, `prompts.py`, `cli.py` | 441 + 89 + 49 + 95 | `test_agent` 54, `test_agent_reliability` 42, `test_architecture_doc` 3 |
| Adapters, grounding, providers | `src/agent/tools.py` (argument schemas, validation, error taxonomy, compact views), `final.py` (Evidence/Notes/grounding), `llm.py` (provider factory, Ollama checks) | 367 + 191 + 245 | `test_grounding` 12, `test_llm_providers` 42, `test_ollama_provider` 41, `test_agent_integration` 25 |
| Frontend | `app.py`, `src/ui/logic.py` (session state, prewarm, trace, service check) | 138 + 397 | `test_ui_app` 22, `test_ui_logic` 35 |
| Cross-cutting | `src/config.py`, `logging_utils.py`, `schemas.py`, `timing.py`, `docker-compose.yml`, `requirements*.txt`, `.env.example`, `pytest.ini`, `tests/conftest.py` + helpers | 60 + 54 + 17 + 93 + 43 | `test_hermetic` 7, `test_timing_and_performance` 20, `test_sample_log` 4, `test_foundation` 4, `test_sanity` 2, `test_architecture` 2 |
| Documentation | `README.md` (504 lines), `docs/architecture.md`, `docs/final_audit.md`, `docs/oulad_dataset_inspection.md`, `CLAUDE.md`, `logs/samples/`, `logs/test_runs/` | ~1,300 | - |

**Known state of the work (so no one assumes it is finished):**
- All three tools and the agent work and are covered by automated tests; the real-LLM behaviour is only partly verified
  (hand tests with `qwen2.5:3b`; Graph+RAG passed once; `ask_user` is rarely chosen natively; see the final audit).
- Uncommitted work from the performance audit exists (constant system prompt, parallel tools, timing spans, RAG relevance
  threshold, ML imputation disclosure, unknown-topic clarification, one-query graph edges). It is not verified live and the
  full suite has not been re-run (**UNKNOWN** result).
- `docs/performance.md` is referenced but does not exist. README and `.env.example` lack the new settings.
- No CI configuration exists in the repository (**UNKNOWN** whether the team wants one).
- A clean-machine install was never tested. The deadline and the team's skills are **UNKNOWN**.

---------------------------------------------------------------------------------------------------------------------

## 2. The six work packages (summary)

| # | Package | One-line ownership |
|---|---|---|
| 1 | **Machine learning & prediction** | data preparation, leakage rules, training, evaluation, saved models, prediction validation and imputation honesty |
| 2 | **RAG & document retrieval** | corpus, chunking, embeddings, ChromaDB, relevance calibration, retrieval quality |
| 3 | **Knowledge graph & Neo4j** | graph model, seed data, Cypher, constraints, query performance, topic matching, graph tool contract |
| 4 | **Agent, LangGraph & decision quality** | workflow, state, routing, five-decision budget, retries, clarification, prompts, architecture document |
| 5 | **Backend, integration & reliability** | tool adapters and validation, error taxonomy, grounding (`final.py`), LLM providers and Ollama, configuration, Docker, logging, reproducible setup, integration tests |
| 6 | **Frontend, testing & performance** | Streamlit app, session handling, timing instrumentation and benchmarks, test infrastructure and reports, live test battery, README, final submission pack |

Why this differs from the starting structure: the agent package is the largest and most coupled part (about 1,500 lines
in six files). Giving it to one person together with the Ollama integration would be the heaviest package, so the provider
and Ollama code, `tools.py` and `final.py` move to package 5, which then owns the "contracts" between tools and agent.
Package 6 takes the timing module and the performance work because the instrumentation is cross-cutting and mostly
measurement and test work; this also balances the ML package (conceptually deep, fewer lines).

---------------------------------------------------------------------------------------------------------------------

## 3. Member packages in detail

### Member 1 - Machine learning & prediction

**Main responsibility.** The prediction tool end to end: why the target is "Future Assessment Performance" (not a final grade
and not withdrawal), how the data are prepared without leakage, how the models were trained and evaluated, and how a
prediction is validated and explained.

**Features and functionality owned**
- Dataset: OULAD tables, click-log aggregation, target construction, student-level group split (seed 42), leakage rules (`oulad_data.py`).
- Two scenarios: early (day 0, pre-start information) and midterm (day 100, scores so far). Feature groups, imputers, scalers, encoders (`build_pipeline`), `RandomForestRegressor` chosen against linear regression and a mean baseline (`train_models`).
- Prediction: scenario selection, required vs optional fields, range and category validation, structured result, imputation disclosure (`imputed_fields`, `imputation_note`), model cache (`load_model`).
- Saved artifacts `models/oulad_*.joblib`, `oulad_metrics.json`; `scripts/train_oulad_model.py`.
- Argument schema `PredictArgs` and its descriptions inside `src/agent/tools.py` (see ownership rule in section 5).

**Files:** `src/tools/oulad_data.py`, `src/tools/oulad_ml_tool.py`, `scripts/train_oulad_model.py`, `models/`, `docs/oulad_dataset_inspection.md`, `archive/uci_ml/` (history only), `tests/test_oulad_data.py`, `tests/test_oulad_ml_tool.py`, `tests/test_shipped_models.py`, `tests/oulad_fixtures.py`.

**Must understand (existing):** the target definition and why early R2 is only 0.17 (midterm 0.53; test MAE 11.69 and 8.67 against baselines 13.15 and 13.73); the leakage list; what the pipeline does with a missing optional field; why the models were trained on one student-level split; how `inputs_used` / `imputed_fields` reach the final answer (`final.py`, owned by member 5).

**Remaining tasks (priority order)**
1. Re-train from the real OULAD download and confirm the committed metrics reproduce (**UNKNOWN** whether they still do after the library updates; the data download is 450 MB). Record the outcome.
2. Sensitivity experiment: how much does the early prediction change when optional fields are given vs imputed? Produce a small table for the discussion and for the honesty note (research task; no model change).
3. Review the prediction contract with member 5: required vs optional lists in `PredictArgs`, error codes (`missing_fields`, `invalid_values`, `unknown_fields`), and the wording the model sees.
4. Add contract tests that every category value stored in the bundle is accepted and every range limit is enforced (extends `test_shipped_models.py`).
5. Write the "ML section" of the README and a one-page model card (target, data, split, metrics, limits).
6. Optional, needs team approval: feature-importance or per-prediction explanation (not in the code today; **do not start without approval**).

**Tests responsible for:** the three ML test files above; the ML part of `test_agent_integration.py` (shared review with member 5).
**Deliverables:** reproduction note, sensitivity table, model card, extended tests, ML README section.
**Dependencies:** member 5 (schema and validation layer, `final.py` evidence lines), member 4 (prompt wording about optional fields), member 6 (timing spans `ml.model_load`, `ml.predict`).
**Estimated workload:** **30 h** (implementation 5, testing 6, research 9, integration 3, debugging 3, documentation 4). **Difficulty:** medium-high (conceptual depth, little code).
**Definition of done:** reproduction result documented; sensitivity table and model card in `docs/`; all ML tests pass against the shipped models; the member can explain target, split, leakage, metrics, imputation and the envelope without notes.

### Member 2 - RAG & document retrieval

**Main responsibility.** Getting relevant, traceable passages out of the document collection, and knowing when the collection does not cover a question.

**Features owned**
- Loading and cleaning (`.pdf`, `.txt`, `.md`, front matter), chunking with overlap (800/100 characters), stable document and chunk ids (`rag_loader.py`).
- Embeddings with `sentence-transformers/all-MiniLM-L6-v2`, persistent ChromaDB with cosine distance, idempotent ingestion, embedding-model mismatch check, search with metadata (`rag_tool.py`).
- Relevance validation: threshold 0.36 calibrated on 38 labelled queries (covered 0.39-0.78, not covered 0.02-0.33, gap 0.057), `sufficient` / `below_threshold` fields.
- `scripts/ingest_docs.py`, the 7 sample documents in `data/docs/`.

**Files:** `src/tools/rag_loader.py`, `src/tools/rag_tool.py`, `scripts/ingest_docs.py`, `data/docs/`, `tests/test_rag_loader.py`, `tests/test_rag_tool.py`, `tests/test_rag_relevance.py`, `tests/test_chroma_rebuild.py`, `tests/rag_helpers.py`; `SearchArgs` in `tools.py` (rule in section 5).

**Must understand:** cosine distance vs similarity (`similarity = 1 - distance`), why a search always returns neighbours, why the threshold is model-specific, how the real-embedding tests differ from the fake-embedder tests (`HashingEmbedder` is a bag of words, not semantic).

**Remaining tasks**
1. Enlarge and diversify the labelled query set (target 80-100 queries, including paraphrases and borderline questions) and re-check the 0.36 threshold and its margin; document the method.
2. Chunk-size study: compare 400 / 800 / 1200 characters on hit rate at k = 1 and 3 for the labelled set (research; change the default only if clearly better).
3. Corpus: the 7 documents are small sample content. Decide with the team whether to add documents (**UNKNOWN**: licensing and source are not defined). Anything added must come with its source and be re-ingested and re-calibrated.
4. Measure embedding load and search time on the real index (with member 6's spans) and report it.
5. Review how the agent phrases search queries (the 3B model chose "Python Programming learning resources"); propose guidance to member 4.
6. Write the RAG README section; keep the fresh-clone rebuild instructions correct.

**Tests responsible for:** the four RAG test files; the RAG parts of the integration tests (with member 5).
**Deliverables:** extended calibration set and report, chunking comparison, corpus decision, README section.
**Dependencies:** member 5 (`SearchArgs`, Evidence excerpts in `final.py`), member 4 (query phrasing), member 6 (spans).
**Estimated workload:** **30 h** (implementation 4, testing 7, research 10, integration 3, debugging 3, documentation 3). **Difficulty:** medium.
**Definition of done:** calibration and chunking reports committed; the real-embedding tests pass from a fresh ingest; the member can explain embeddings, cosine similarity, chunking, persistence, idempotent ingestion and the threshold and its limits.

### Member 3 - Knowledge graph & Neo4j

**Main responsibility.** The graph model and every Cypher query behind the graph tool, and its correctness and speed.

**Features owned**
- Schema: Course, Subject, Topic, Skill, LearningResource; HAS_SUBJECT, CONTAINS_TOPIC, PREREQUISITE_OF, RELATED_TO, TEACHES, RECOMMENDS; five uniqueness constraints; namespace isolation (`edu_sample`, test namespaces).
- Seeding: `initialize_graph` (MERGE, idempotent, integrity check for cycles and orphan topics), `scripts/seed_graph.py`, `sample_graph.cypher` (278 lines).
- Queries: prerequisites, dependents, related, resources, topics covered, search, schema, and the one-query `find_direct_prerequisites`; topic resolution with name keys and "did you mean" suggestions; error mapping (`neo4j_unavailable`, `topic_not_found`, `scope_not_found`).
- Driver lifecycle (`get_driver`, cached drivers, timeouts).

**Files:** `src/tools/graph_tool.py`, `data/graph/sample_graph.cypher`, `scripts/seed_graph.py`, Neo4j service in `docker-compose.yml` (shared with member 5, who owns the file), `tests/test_graph_tool.py`; `GraphArgs` and the graph adapter in `tools.py` (rule in section 5).

**Must understand:** why prerequisites are a variable-length traversal and how the shortest path is picked; why queries use parameters and never raw Cypher from the model; the Subject-vs-Topic distinction (the model once asked for the prerequisites of a *subject*); what `topics_covered` plus edges returns.

**Remaining tasks**
1. Review constraints and indexes with `PROFILE` / `EXPLAIN` for the main queries; add an index only if the profile justifies it (**UNKNOWN** whether any query is slow on 120 nodes; likely not). Record the numbers.
2. Topic matching: evaluate `difflib` suggestions on a list of realistic mistyped or ambiguous names ("Mathematics", "python programing", ...) and decide whether suggestions need ranking or a subject-level fallback.
3. Fresh-volume reproducibility: start Neo4j from an empty volume in a throw-away project name, run the seed script, compare counts (120 / 247) - **UNKNOWN** whether this was ever done from empty. Never touch the real `neo4j_data` volume.
4. Content review: the graph is sample content; check that PREREQUISITE_OF has no cycles, resources have levels and ranks, and difficulty is consistent; propose extensions only with the team's approval.
5. Support the Graph+RAG scenario: define what a "learning plan" should read from the graph (topics, order by prerequisite and difficulty) and give member 4 a recommended query sequence.
6. Write the graph README section and a diagram of the schema.

**Tests responsible for:** `test_graph_tool.py` (60 functions: about 49 cases need a live database, the rest are offline validation) and the graph parts of the integration tests.
**Deliverables:** query profile table, suggestion evaluation, fresh-volume reproduction note, schema diagram, README section.
**Dependencies:** member 5 (adapter, error taxonomy, compose file), member 4 (query sequences, clarification wording), member 6 (spans, live scenarios).
**Estimated workload:** **31 h** (implementation 6, testing 7, research 6, integration 4, debugging 5, documentation 3). **Difficulty:** medium-high (Cypher, graph semantics).
**Definition of done:** profile and reproduction notes committed; `test_graph_tool.py` passes with Neo4j running (and reports clearly when it is not); the member can draw the schema, explain each Cypher query and constraint, and justify parameterised queries.

### Member 4 - Agent, LangGraph & decision quality

**Main responsibility.** The workflow itself: how decisions are made, counted, retried and ended, and how the agent behaves with a small local model.

**Features owned**
- `StateGraph`: nodes `decide`, `execute_tools`, `clarify`, `finalize`; conditional routing (`route_after_decide`, `route_after_tools`); typed state (`AgentState`, including `iteration`, `retry_count`, `timings`).
- The five-decision budget; early stop; forced answer with unresolved items at the limit; retry nudges (at most 2, each counted); prose-clarification fallback; unknown-topic clarification; same-run resumption after a question; at most 4 tools per decision; parallel tool execution.
- Prompts (`DECISION_PROMPT`, constant system prompt with a trailing decision note, `FINALIZE_PROMPT`, retry notes).
- `AdvisorAgent` (history, resume, `warm_up`), `AgentResult`, the CLI (`scripts/chat_agent.py`, `cli.py`).
- `docs/architecture.md` (diagrams and their test).

**Files:** `src/agent/graph.py`, `state.py`, `prompts.py`, `cli.py`, `__init__.py`, `scripts/chat_agent.py`, `docs/architecture.md`, `tests/test_agent.py`, `tests/test_agent_reliability.py`, `tests/test_architecture_doc.py`, `tests/agent_helpers.py`.

**Must understand:** what counts as a decision and why retries use the same budget; how clarification resumes with the counter preserved; why the system prompt must stay constant (cacheable prefix); which behaviours are code guarantees (limit, evidence) and which depend on the model (tool choice, wording).

**Remaining tasks**
1. Build a fixed scenario set (the seven hand scenarios plus the Graph+RAG and unknown-topic cases) and a recording sheet, so decision quality can be compared before/after any prompt change (research and test design; run live runs with member 6).
2. Verify live (small number of runs) the changes that exist only in scripted tests: constant system prompt, unknown-topic question, "keep the answer short" rule, optional-field wording. Report failures honestly; do not tune the prompt to one demo question.
3. Review the retry and prose-clarification heuristics for false positives (a normal answer treated as a clarification, a clarification missed).
4. Thread safety review of parallel tool execution with real tools (shared embedder, Neo4j driver) - write a test or document the assumption.
5. Keep `docs/architecture.md` aligned with the code (the test checks nodes, state fields and constants only).
6. Prepare the "why LangGraph, why this routing" explanation for the discussion.

**Tests responsible for:** `test_agent.py` (54), `test_agent_reliability.py` (42), `test_architecture_doc.py` (3).
**Deliverables:** scenario set and results sheet, heuristic review, thread-safety note or test, current architecture document.
**Dependencies:** member 5 (adapters, `final.py`, providers), member 2 and 3 (what their tools return and how queries should be phrased), member 6 (live runs, timing), member 1 (optional-field wording).
**Estimated workload:** **32 h** (implementation 6, testing 7, research 6, integration 5, debugging 5, documentation 3). **Difficulty:** high.
**Definition of done:** live verification table (pass / fail per scenario, with timings from member 6) committed; no unexplained failing agent test; the member can walk through one request step by step, name every state field, and explain the limit, retry, clarification and parallel-execution rules without notes.

### Member 5 - Backend, integration & reliability

**Main responsibility.** The contracts that join tools, agent and model: validation before execution, structured errors, grounded answers, provider integration, configuration and reproducible setup.

**Features owned**
- Tool registry and adapters (`build_tools`, `run_tool`, argument schemas shared by the three tools, `validation_error`, `error_kind`, correctable/ask error lists, `compact_for_llm`, `redact_input`, `summarize_output`, guard against invented ML arguments, subject-vs-topic error, topic edges adapter).
- Answer assembly: Evidence and Notes, relevance and imputation notes, unsupported-claim heuristics (`final.py`).
- LLM factory and Ollama integration: provider selection, model checks, `keep_alive`, timeouts, error redaction (`llm.py`); Ollama service in `docker-compose.yml`.
- Configuration and logging: `config.py`, `.env.example`, `logging_utils.py` (iteration log fields, redaction), `schemas.py` (the envelope).
- Packaging: `requirements.txt`, `requirements-lock.txt`, `pytest.ini`, Docker Compose, the git-ignore rules.

**Files:** `src/agent/tools.py`, `final.py`, `llm.py`, `src/config.py`, `src/logging_utils.py`, `src/schemas.py`, `docker-compose.yml`, `.env.example`, `requirements*.txt`, `.gitignore`, `tests/test_grounding.py`, `tests/test_llm_providers.py`, `tests/test_ollama_provider.py`, `tests/test_agent_integration.py`, `tests/test_hermetic.py`, `tests/test_sample_log.py`, `tests/test_foundation.py`.

**Must understand:** the envelope and error-code convention; how an invalid argument is stopped before any tool runs; why failed results never become evidence; how the Ollama request is built (`num_ctx`, `num_predict`, `keep_alive`) and why tests are hermetic.

**Remaining tasks**
1. Contract document: one table of every tool's input schema, output keys and error codes (with owners 1-3 signing off). Mark each error as retryable / ask-the-student / final.
2. Add the new settings (`OLLAMA_KEEP_ALIVE`, `RAG_MIN_SIMILARITY`) to `.env.example` and the README configuration table; confirm default values with the owners.
3. Fresh-clone setup verification on a second machine (**UNKNOWN**: never done): install, start services, seed, ingest, run tests; fix every instruction that fails.
4. Grounding review: list what `unsupported_claims` can and cannot detect; decide with the team whether a stricter check is wanted (needs approval).
5. Dependency and secrets audit: lock file matches `requirements.txt`; no keys in tracked files; log redaction test still valid.
6. Optional: a CI workflow running the offline tests (**UNKNOWN** whether wanted; none exists today).
7. Re-run `test_agent_integration.py` with Neo4j up after every contract change.

**Tests responsible for:** the seven test files above (about 135 test functions) and the shared integration tests.
**Deliverables:** contract table, updated configuration docs, fresh-clone report, grounding limits note, passing integration tests.
**Dependencies:** all owners (any schema change goes through this member), member 6 (documentation merge).
**Estimated workload:** **33 h** (implementation 6, testing 7, research 4, integration 8, debugging 4, documentation 4). **Difficulty:** high (the most coupling).
**Definition of done:** the contract table matches the code (a test or script checks it); a clean setup following the README succeeds on another machine; the member can explain validation, the error taxonomy, grounding and the provider/Ollama request.

### Member 6 - Frontend, testing & performance

**Main responsibility.** What the user sees, how fast it is and how anyone can prove it works.

**Features owned**
- Streamlit app and logic: chat, pending-input protocol (duplicate submit ignored), clarification input, execution details (trace of decisions and tools), friendly errors, service check, new conversation, one agent per browser session, once-per-process prewarm.
- Timing instrumentation (`src/timing.py`): spans for request, model decisions (with Ollama's own durations), tools, Neo4j, embedding, Chroma, ML; `logs/agent_timings.jsonl`.
- Test infrastructure: `tests/conftest.py` (hermetic settings, real/simulated/mixed/offline categories, Neo4j-skipped warning), markers, reports under `logs/test_runs/`.
- Performance: benchmarks (cold vs warm, per scenario, medians), `docs/performance.md` (missing today), the hardware-limit explanation.
- Documentation merge: `README.md`, `docs/final_audit.md`, `logs/samples/`, the submission checklist.

**Files:** `app.py`, `src/ui/logic.py`, `src/timing.py`, `tests/conftest.py`, `tests/test_ui_app.py`, `tests/test_ui_logic.py`, `tests/test_timing_and_performance.py`, `tests/test_sanity.py`, `tests/test_architecture.py`, `README.md` (merge owner), `docs/final_audit.md`, `logs/samples/`, `logs/test_runs/`.

**Must understand:** Streamlit reruns and `session_state`; why input is queued then processed; what each span name measures; what the hardware can and cannot do (measured generation speed 3-7 tokens/s on the 12-thread laptop CPU).

**Remaining tasks**
1. Run the full suite with Neo4j up and record the result (**currently UNKNOWN**); archive the log.
2. Execute the live battery (cold start, then the 11 scenarios, repeated for medians) one request at a time, only when memory is free; write `docs/performance.md` with before/after tables and the hardware explanation. If a target is unreachable, say why with the measurements.
3. Start the real Streamlit app and test: new session isolation (two browser tabs), duplicate submit, clarification flow, service check, prewarm behaviour.
4. Check that the spans appear in a live run for RAG and ML as well (only Neo4j spans were observed live).
5. Merge the members' README sections and fix every outdated command; update `docs/final_audit.md`.
6. Prepare the final submission pack and checklist (section 8).

**Tests responsible for:** UI (57 functions), timing (20), infrastructure tests; the test-report categories.
**Deliverables:** full-suite log, `docs/performance.md`, UI test notes with screenshots, merged README, submission pack.
**Dependencies:** everyone (needs their sections and live runs); member 4 for scenarios, member 5 for configuration docs.
**Estimated workload:** **30 h** (implementation 4, testing 8, research 3, integration 4, debugging 4, documentation 7; the live runs are slow on 8 GB machines and are counted under testing). **Difficulty:** medium.
**Definition of done:** full suite green or every failure explained; performance document based on measured numbers; the app runs end to end in a browser; the member can explain Streamlit state handling, the instrumentation and the measured limits.

---------------------------------------------------------------------------------------------------------------------

## 4. Fairness check

Scores 1 (low) to 5 (high) are my judgement from the code and the open tasks above, not measurements.

| Dimension | M1 ML | M2 RAG | M3 Graph | M4 Agent | M5 Backend | M6 Front/Test/Perf |
|---|---|---|---|---|---|---|
| Implementation complexity | 3 | 3 | 4 | 5 | 4 | 3 |
| Testing effort | 3 | 3 | 4 | 4 | 4 | 4 |
| Research | 5 | 5 | 3 | 3 | 2 | 2 |
| Integration difficulty | 2 | 2 | 3 | 5 | 5 | 3 |
| Debugging effort | 2 | 2 | 3 | 4 | 3 | 3 |
| Documentation | 3 | 2 | 2 | 2 | 3 | 5 |
| **Sum** | 18 | 17 | 19 | 23 | 21 | 20 |
| **Estimated hours** | 30 | 30 | 31 | 32 | 33 | 30 |

Total about 186 hours, about 31 per member. The agent package scores highest on complexity, so it is capped by moving the provider/Ollama
code, `tools.py` and `final.py` to member 5, and the extra live-run effort is shared with member 6. Members 1 and 2 carry less code but
more research (experiments that must be run, interpreted and defended). If one package turns out larger, move these tasks: M4's
"thread-safety review" to M5, M6's "documentation merge" to M1, M2's "chunk study" to M3. Revisit after the first checkpoint.

---------------------------------------------------------------------------------------------------------------------

## 5. Shared interfaces, ownership and change rules

### 5.1 Contracts (single source of truth)
| Contract | Where | Owner | Consumers |
|---|---|---|---|
| Tool envelope `{status, data, error}`; error text starts with a stable code | `src/schemas.py` | M5 | M1, M2, M3 (producers); M4, M6 (consumers) |
| Tool functions: `predict_future_assessment`, `search_knowledge_base`, `find_prerequisites`, `find_dependent_topics`, `find_related_topics`, `find_learning_resources`, `find_topics_covered`, `search_graph`, `get_graph_schema`, `find_direct_prerequisites` | `src/tools/*` | M1 / M2 / M3 | M5 adapters |
| Argument schemas and the registry (`ToolSpec`, `PredictArgs`, `SearchArgs`, `GraphArgs`, `AskArgs`) | `src/agent/tools.py` | **M5 owns the file**; M1, M2, M3 own the content of their own schema class and descriptions (changed only by a pull request that M5 reviews) | M4 |
| Agent state and result (`AgentState`, `AgentResult`, log entry, `timings`) | `src/agent/state.py`, `graph.py`, `logging_utils.py` | M4 (state, result), M5 (log entry format) | M6 (UI, trace), all |
| Timing span schema (`operation`, `start`, `end`, `duration_ms`, `success`, `run_id`, `detail`) and the span names | `src/timing.py` | M6 | M1, M2, M3, M4, M5 add spans using `timing.span(...)` |
| UI-agent contract: `AdvisorAgent.ask`, `.reset`, `.awaiting_clarification`, `.warm_up`, `AgentResult` fields | `src/agent/graph.py` | M4 | M6 |
| Settings and environment variables | `src/config.py`, `.env.example` | M5 | everyone (a new setting needs M5's review) |
| Evidence and Notes format | `src/agent/final.py` | M5 (tool owners write their own evidence lines through a pull request) | M4, M6 |
| Services and ports (Neo4j 7687, Ollama 11434, Streamlit 8501) | `docker-compose.yml`, README | M5 | M3, M6 |

### 5.2 File ownership (no file has two owners)
- M1: `oulad_data.py`, `oulad_ml_tool.py`, `train_oulad_model.py`, `models/`, ML tests and fixtures, `docs/oulad_dataset_inspection.md`.
- M2: `rag_loader.py`, `rag_tool.py`, `ingest_docs.py`, `data/docs/`, RAG tests and helpers.
- M3: `graph_tool.py`, `sample_graph.cypher`, `seed_graph.py`, graph tests.
- M4: `graph.py`, `state.py`, `prompts.py`, `cli.py`, `chat_agent.py`, `docs/architecture.md`, agent and architecture tests, `agent_helpers.py`.
- M5: `tools.py`, `final.py`, `llm.py`, `config.py`, `logging_utils.py`, `schemas.py`, `docker-compose.yml`, `.env.example`, `requirements*.txt`, `.gitignore`, provider/grounding/integration/hermetic tests.
- M6: `app.py`, `ui/logic.py`, `timing.py`, `conftest.py`, `pytest.ini`, UI/timing tests, `README.md` (merge owner), `docs/final_audit.md`, `docs/performance.md`, `logs/`.
- `CLAUDE.md` (project rules) and `AUDIT_PROGRESS_RECOVERY.md`: M6 keeps them; changes need team agreement.

### 5.3 Working rules
1. One branch per member from the shared integration branch; merge through pull requests reviewed by the owner of any touched file.
2. Do not edit a file you do not own; open a request to the owner with the exact change. The three owners of `tools.py` content edit only their own schema class.
3. Never weaken or delete a test to make it pass; a test that encodes an old behaviour is changed together with its owner and with a reason in the commit message.
4. Never run `docker compose down -v`; never delete `neo4j_data`, `chroma_db/` or `models/`.
5. Live model runs: one generation at a time, only when free RAM is sufficient (the 8 GB laptops are marginal).
6. Report results exactly: a mocked or scripted test is not proof of live model behaviour.

---------------------------------------------------------------------------------------------------------------------

## 6. Dependency map and integration order

```mermaid
flowchart LR
    M5[M5 contracts: schemas, tools.py, config, providers, final.py]
    M1[M1 ML tool] --> M5
    M2[M2 RAG tool] --> M5
    M3[M3 Graph tool] --> M5
    M5 --> M4[M4 Agent workflow]
    M4 --> M6[M6 UI, timing, tests, docs]
    M6 -. spans, reports .-> M1
    M6 -. spans, reports .-> M2
    M6 -. spans, reports .-> M3
    M4 -. prompt wording .-> M1
    M4 -. query phrasing .-> M2
    M4 -. query sequences .-> M3
```

Integration order (each step must pass its checkpoint before the next):
1. **Stabilise.** Everyone runs their own tests; M6 runs the full suite with Neo4j up and publishes the result. Commit the audit branch (**decision needed**: who commits the current uncommitted work).
2. **Contracts.** M5 publishes the contract table; M1-M3 confirm their parts.
3. **Tools alone.** M1, M2, M3 finish their remaining tasks against the real artifacts (shipped models, real embeddings, real Neo4j).
4. **Agent with real tools, scripted model.** M4 and M5 run the integration tests.
5. **Agent with the real model.** M4 and M6 run the scenario set live, one request at a time; failures go back to the owner of the failing layer.
6. **UI end to end.** M6 tests the browser flow on the integrated build.
7. **Documentation and submission pack.** M6 merges; every member reviews their section.

---------------------------------------------------------------------------------------------------------------------

## 7. Responsibility matrix (R = responsible, A = approves, C = consulted, I = informed)

| Deliverable | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| ML pipeline, models, model card | R/A | I | I | C | C | I |
| RAG pipeline, calibration, corpus | I | R/A | I | C | C | I |
| Graph model, seed, queries | I | I | R/A | C | C | I |
| Agent workflow, prompts, budget | C | C | C | R/A | C | C |
| Tool adapters, validation, error codes | C | C | C | C | R/A | I |
| Grounding and Evidence (`final.py`) | C | C | C | C | R/A | I |
| Ollama and providers, configuration | I | I | I | C | R/A | C |
| Streamlit app and session handling | I | I | I | C | C | R/A |
| Timing spans and performance report | C | C | C | C | C | R/A |
| Test infrastructure and reports | C | C | C | C | C | R/A |
| Integration tests | C | C | C | C | R/A | C |
| Live scenario set and results | C | C | C | R/A | C | R |
| Architecture document | I | I | I | R/A | C | I |
| README (merged) | R (own section) | R | R | R | R | A |
| Final submission pack | C | C | C | C | C | R/A |

---------------------------------------------------------------------------------------------------------------------

## 8. Schedule, milestones and acceptance

The deadline is **UNKNOWN**; the plan below assumes four weeks and should be compressed or stretched proportionally.

| Week | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| 1 | read code; retrain reproduction | read code; extend labelled queries | read code; profile queries | read code; scenario set | contract table; fresh-clone attempt | full suite run; plan benchmarks |
| 2 | sensitivity experiment; contract tests | chunk study; corpus decision | topic-matching evaluation; fresh-volume check | verify prompt and clarification live | config docs; grounding review | live battery (cold/warm); performance doc |
| 3 | model card; README section | calibration report; README section | schema diagram; README section | heuristic and thread-safety review | integration tests green; dependency audit | Streamlit end-to-end tests; README merge |
| 4 | rehearsal | rehearsal | rehearsal | architecture update; rehearsal | final reproducibility run | submission pack; rehearsal |

Checkpoints:
- **C1 (end of week 1):** full-suite result known; contracts agreed; no unowned file.
- **C2 (end of week 2):** every tool has its reports; live scenarios run once with results recorded (pass/fail honestly).
- **C3 (end of week 3):** integration tests green with Neo4j up; README sections written; the app runs in a browser.
- **C4 (end of week 4):** clean setup succeeds on a second machine; submission pack complete.

Final acceptance criteria:
1. Full suite passes with Neo4j running; no silently skipped integration test (the report warns when Neo4j is down).
2. Saved models, rebuildable vector database (documented command), Neo4j scripts, README, architecture diagram, test logs and a real-run sample log are present.
3. Live results are documented as measured, including failures and the hardware limits; no scripted test is presented as live evidence.
4. No secrets or personal data in tracked files; `.env` untracked.
5. Each member can, without notes, explain and defend their package: concepts, code, design choices, limits and their own contribution (rehearsal in week 4: each member presents for 10 minutes and is questioned by two others).

Submission checklist (owner M6): source, `models/`, `data/docs/` and `data/graph/`, scripts, `docker-compose.yml`, `requirements.txt`, `.env.example`, README, `docs/architecture.md`, `docs/final_audit.md`, `docs/performance.md`, `logs/test_runs/` (latest full log), `logs/samples/`.

---------------------------------------------------------------------------------------------------------------------

## 9. Discussion preparation (what each member must be able to answer)

| Member | Example questions the instructor can ask | Where the answer is |
|---|---|---|
| M1 | Why is the target not the final grade? How do you prevent leakage? Why is early R2 only 0.17? What happens to a missing optional field? | `oulad_data.py` header, `train_models`, `predict_future_assessment`, metrics file |
| M2 | Why cosine similarity? What is a chunk and why overlap? Why can a search return irrelevant passages and how do you detect it? | `chunk_text`, `search_knowledge_base`, `relevance_threshold`, `test_rag_relevance.py` |
| M3 | Why a graph for prerequisites? How is the shortest prerequisite path found? Why parameterised Cypher? Why did "Python programming" fail? | `Q_PREREQUISITES`, `_resolve`, `find_topics_covered`, `wrong_query_type` in `tools.py` |
| M4 | What is a decision? What happens at decision five? How do retries count? How does clarification resume? | `graph.py` (`route_after_tools`, `_retry_note`, `ask`), `docs/architecture.md` |
| M5 | How are bad arguments stopped? Why are failed results not evidence? What can the grounding check not detect? How is the Ollama request built? | `run_tool`, `validation_error`, `final.py`, `llm.py::_build_ollama` |
| M6 | How does Streamlit keep one conversation per user? What do the timing spans show? Why is the answer slow on this machine? | `ui/logic.py`, `timing.py`, `docs/performance.md` (to be written) |

Everyone must also be able to describe the whole flow in two minutes (question, decision, tool, evidence, answer) and the
limits of the live-model evidence. Understanding is not proven by passing tests; use the rehearsals to check it.

---------------------------------------------------------------------------------------------------------------------

## 10. Open items needing a team decision (marked UNKNOWN above)
1. Who commits and merges the uncommitted audit branch work, and into which branch.
2. The real deadline and the demonstration format (live model or cloud model; the local model is slow on 8 GB laptops).
3. Whether to add documents to the corpus (source and licence) or extend the graph content.
4. Whether a CI workflow and optional features (feature importance, stricter grounding check) are wanted; both need approval.
5. Whether the fresh-clone installation and the fresh-volume Neo4j reproduction can be tested on a second machine.
