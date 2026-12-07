# Team file ownership matrix - Student Performance Advisor (SPA)

Built from the actual repository (`git ls-files` plus untracked files that are not ignored, inspected on branch
`perf-reliability-audit`), the real import graph between the modules, and the actual contents of the shared files.
No file name below is invented. Paths are relative to the project root.

## 0. Things the information given to me does not contain (flagged, not invented)

| Missing information | What I did | What the team must provide |
|---|---|---|
| **Names of the six members** | Used the previous packages as **Member 1 ... Member 6**; the "Full name" cell says `NOT PROVIDED` | Fill the names in section 2 and in `INDIVIDUAL_TASK_CARDS.md` |
| **Who the team lead is** | Defined "Lead approval" as a column; the lead is `NOT NAMED` | Name the lead (or a rota). Until then, files marked **LEAD** need approval from whoever the team designates |
| Deadline | Not used | State it |
| Git workflow in use (branches, who merges) | Proposed one in `TEAM_INTEGRATION_PLAN.md` | Confirm or replace |
| Whether a `CODEOWNERS` file or CI is wanted | None exists in the repository; I did **not** create one | Decide |

Packages (unchanged from `TEAM_WORK_DISTRIBUTION.md`): **M1** Machine learning & prediction, **M2** RAG & document retrieval,
**M3** Knowledge graph & Neo4j, **M4** Agent, LangGraph & decision quality, **M5** Backend, integration & reliability,
**M6** Frontend, testing & performance. Differences from the previous document are listed in section 6 and are the only changes.

## 1. What the repository contains (verified tree)

| Area | Paths |
|---|---|
| Source, shared plumbing | `src/__init__.py`, `src/config.py`, `src/schemas.py`, `src/logging_utils.py`, `src/timing.py` |
| Tools (independent of the agent: no `langgraph`/`langchain` imports) | `src/tools/__init__.py`, `oulad_data.py`, `oulad_ml_tool.py`, `rag_loader.py`, `rag_tool.py`, `graph_tool.py` |
| Agent | `src/agent/__init__.py`, `state.py`, `prompts.py`, `graph.py`, `cli.py`, `tools.py`, `final.py`, `llm.py` |
| UI | `app.py`, `src/ui/__init__.py`, `src/ui/logic.py` |
| Scripts | `scripts/train_oulad_model.py`, `ingest_docs.py`, `seed_graph.py`, `chat_agent.py` |
| Data and artifacts | `data/docs/*` (7 documents), `data/graph/sample_graph.cypher`, `models/oulad_early.joblib`, `models/oulad_midterm.joblib`, `models/oulad_metrics.json` |
| Tests | 23 `tests/test_*.py` files, `tests/__init__.py`, `tests/conftest.py`, 4 helper modules |
| Infrastructure and configuration | `docker-compose.yml`, `requirements.txt`, `requirements-lock.txt`, `.env.example`, `.gitignore`, `pytest.ini` |
| Documentation and evidence | `README.md`, `CLAUDE.md`, `docs/*.md`, `logs/samples/*`, `logs/test_runs/*.log`, the report files in the root |
| Archived | `archive/uci_ml/*` (the first, superseded ML experiment; referenced by no active code, guarded by `tests/test_architecture.py`) |
| **Not in git (ignored, local only)** | `.env` (never read or shared), `.venv/`, `chroma_db/` (rebuilt by `scripts/ingest_docs.py`), `data/raw/`, `data/processed/` (OULAD download and cache), `logs/agent_runs.jsonl`, `logs/agent_timings.jsonl`, `.pytest_cache/`, `.claude/` (tool worktrees) |

## 2. Member summary tables

(Required columns: Member, Role, Primary files, Secondary files, Tests owned, Deliverables, Dependencies, Integration points.
Primary = sole owner, edits freely. Secondary = may edit only inside the stated zone and under the stated condition, see section 4.)

### Member 1

| Category | Details |
|---|---|
| Member | Full name: `NOT PROVIDED` (Member 1) |
| Role | Machine-learning pipeline: OULAD data preparation and leakage rules, training and evaluation, saved models, prediction validation and imputation honesty |
| Primary files | `src/tools/oulad_data.py`, `src/tools/oulad_ml_tool.py`, `scripts/train_oulad_model.py`, `models/oulad_early.joblib`, `models/oulad_midterm.joblib`, `models/oulad_metrics.json`, `docs/oulad_dataset_inspection.md`, `archive/uci_ml/README.md`, `archive/uci_ml/ml_tool.py`, `archive/uci_ml/train_model.py`, `archive/uci_ml/test_ml_tool.py`, `archive/uci_ml/data/student-mat.csv`, `archive/uci_ml/models/metrics.json`, `archive/uci_ml/models/model.joblib` (archived files are frozen: do not edit) |
| Secondary files | `src/agent/tools.py` - zone **PredictArgs** (class) and the ML branches `ml()` in `build_tools`, `ungrounded_ml_args`; `src/agent/final.py` - the ML branch of `evidence_lines` and the ML part of `note_lines`; `README.md` - headings from `## ML tool` to `### Archived: UCI implementation`; `docs/final_audit.md` rows for the ML tool (via request to M6) |
| Tests owned | `tests/test_oulad_data.py`, `tests/test_oulad_ml_tool.py`, `tests/test_shipped_models.py`, `tests/test_architecture.py`, `tests/oulad_fixtures.py` |
| Expected deliverables | Retraining reproduction note (metrics reproduce or not); early-scenario sensitivity table (optional fields given vs imputed); contract tests (every saved category accepted, every range enforced); model card in `docs/` (new file, proposed name `docs/model_card.md`); README ML section current |
| Dependencies | M5 (reviews `PredictArgs` and the ML error codes), M4 (prompt wording about optional fields in `src/agent/prompts.py`), M6 (spans `ml.model_load`, `ml.predict`) |
| Integration points | `predict_future_assessment(features, scenario, model_dir) -> ToolResult` is called by `src/agent/tools.py::build_tools`; its result keys are read by `src/agent/final.py`, `compact_for_llm`, `summarize_output`, `src/ui/logic.py` (service check) |

### Member 2

| Category | Details |
|---|---|
| Member | Full name: `NOT PROVIDED` (Member 2) |
| Role | Document pipeline and semantic search: loading, chunking, embeddings, ChromaDB, relevance calibration, retrieval quality |
| Primary files | `src/tools/rag_loader.py`, `src/tools/rag_tool.py`, `scripts/ingest_docs.py`, `data/docs/active_reading_and_note_taking.md`, `data/docs/active_recall_and_spaced_repetition.md`, `data/docs/exam_preparation.md`, `data/docs/focus_breaks_and_sleep.md`, `data/docs/motivation_and_procrastination.md`, `data/docs/staying_on_track_online_courses.txt`, `data/docs/time_management_and_planning.md` |
| Secondary files | `src/agent/tools.py` - zone **SearchArgs** and the `rag()` closure in `build_tools`; `src/agent/final.py` - RAG branch of `evidence_lines` (excerpts), `_supports`, `_snippet`, the RAG notes in `note_lines`; `README.md` - headings from `## RAG tool` to its `### Limitations`, and `### Initialize ChromaDB` inside `## Operating guide` |
| Tests owned | `tests/test_rag_loader.py`, `tests/test_rag_tool.py`, `tests/test_rag_relevance.py`, `tests/test_chroma_rebuild.py`, `tests/rag_helpers.py` |
| Expected deliverables | Enlarged labelled query set (80-100) and threshold re-check; chunk-size comparison; corpus decision (documents added only with a stated source); retrieval timing from the real index; README RAG section current |
| Dependencies | M5 (`SearchArgs`, Evidence rendering), M4 (how the model phrases search queries), M6 (spans `embedding.generate`, `chroma.open_collection`, `chroma.retrieve`) |
| Integration points | `search_knowledge_base(query, top_k, collection_name, chroma_path, embedder, min_similarity) -> ToolResult` called from `build_tools`; keys read: `results[source, page, title, chunk_id, similarity, text]`, `sufficient`, `best_similarity`, `min_similarity`, `below_threshold`; `src/ui/logic.py::_warm_embedder` calls `rag_tool.default_embedder()` |

### Member 3

| Category | Details |
|---|---|
| Member | Full name: `NOT PROVIDED` (Member 3) |
| Role | Knowledge graph: model, seed data, Cypher queries, constraints, topic matching, query performance |
| Primary files | `src/tools/graph_tool.py`, `data/graph/sample_graph.cypher`, `scripts/seed_graph.py` |
| Secondary files | `src/agent/tools.py` - zone **GraphArgs**, `graph()` / `graph_query()` closures, `with_prerequisite_edges`, `MAX_EDGE_TOPICS`, `TOPIC_QUERIES`, `GRAPH_QUERY_TYPES`; `src/agent/final.py` - `_graph_line` and the graph part of `evidence_lines`; `src/agent/graph.py` - **only** `_unknown_topic_question` (request to M4, who applies the change); `docker-compose.yml` - the `neo4j` service (request to M5); `README.md` - headings from `## Graph tool` to its `### Limitations` |
| Tests owned | `tests/test_graph_tool.py` |
| Expected deliverables | Query profile table; evaluation of "did you mean" suggestions on mistyped and ambiguous names; fresh-volume seeding reproduction in a **throw-away** project (never the real volume); schema diagram; README graph section current |
| Dependencies | M5 (adapter, error codes, compose file), M4 (query sequences for plans, wording of clarification), M6 (span `neo4j.query`, live scenarios) |
| Integration points | Functions `find_prerequisites`, `find_dependent_topics`, `find_related_topics`, `find_learning_resources`, `find_topics_covered`, `search_graph`, `get_graph_schema`, `find_direct_prerequisites`, `initialize_graph`, `check_connection` -> `ToolResult`; called by `build_tools`, `scripts/seed_graph.py`, `src/ui/logic.py` (`_warm_neo4j`, `service_status`) |

### Member 4

| Category | Details |
|---|---|
| Member | Full name: `NOT PROVIDED` (Member 4) |
| Role | LangGraph workflow, state, routing, five-decision budget, retries, clarification, prompts, decision quality with the local model |
| Primary files | `src/agent/graph.py`, `src/agent/state.py`, `src/agent/prompts.py`, `src/agent/cli.py`, `src/agent/__init__.py`, `scripts/chat_agent.py`, `docs/architecture.md` |
| Secondary files | `src/ui/logic.py` - read-only contract: `AdvisorAgent`/`AgentResult` use (changes only through M6); `README.md` - headings `## Agent` intro, `### State`, `### Decisions, tools and the 5-iteration limit`, `### Reliability tuning and live results`, `### Command-line interface`, `### Limitations` (agent) |
| Tests owned | `tests/test_agent.py`, `tests/test_agent_reliability.py`, `tests/test_architecture_doc.py`, `tests/agent_helpers.py` (**SHARED**, see section 4) |
| Expected deliverables | Fixed scenario set and results sheet; live verification of the changes that exist only in scripted tests; review of the retry and prose-clarification heuristics; thread-safety note or test for parallel tools; architecture document current |
| Dependencies | M5 (`tools.py`, `final.py`, `llm.py` behaviour), M1/M2/M3 (tool result keys, query guidance), M6 (live runs, timing) |
| Integration points | Imports `tools.py` (`build_tools`, `run_tool` helpers), `final.py` (`assemble_final`), `llm.py` (`build_default_llm`, `redact_secrets`), `logging_utils.py`, `timing.py`; exposes `AdvisorAgent.ask / reset / awaiting_clarification / warm_up` and `AgentResult` to `src/ui/logic.py` and `cli.py` |

### Member 5

| Category | Details |
|---|---|
| Member | Full name: `NOT PROVIDED` (Member 5) |
| Role | Contracts between tools, agent and model: validation, error taxonomy, grounding, providers and Ollama, configuration, logging, Docker, reproducible setup |
| Primary files | `src/agent/tools.py` (**SHARED**), `src/agent/final.py` (**SHARED**), `src/agent/llm.py`, `src/config.py` (**SHARED**), `src/schemas.py` (**SHARED, frozen**), `src/logging_utils.py`, `docker-compose.yml` (**SHARED**), `.env.example`, `requirements.txt`, `requirements-lock.txt`, `.gitignore` |
| Secondary files | `tests/conftest.py` - only the fixture `_hermetic_llm_settings` (when a new setting is added); `src/agent/graph.py` - only through a request to M4; `README.md` - `## Prerequisites`, `## Setup from a clean checkout`, `### Configuration`, `### Local LLM with Ollama (Docker)`, `### Logging`, `### Tool results and grounded answers`, the root `## Configuration` |
| Tests owned | `tests/test_agent_integration.py` (**SHARED**, zones in section 4), `tests/test_grounding.py`, `tests/test_llm_providers.py`, `tests/test_ollama_provider.py`, `tests/test_foundation.py`, `tests/test_sanity.py` |
| Expected deliverables | Contract table (each tool's inputs, output keys, error codes and their class: retryable / ask-the-student / final); new settings in `.env.example` and the README; fresh-clone installation report from a second machine; grounding-limits note; integration tests green with Neo4j up |
| Dependencies | M1, M2, M3 (their schema classes and result keys), M4 (consumer of the adapters), M6 (README merge) |
| Integration points | `ToolResult` envelope (`src/schemas.py`) used by all tools; `build_tools` / `run_tool` / `compact_for_llm` / `summarize_output` used by `graph.py`; `assemble_final` used by `graph.py`; `build_default_llm` used by `graph.py` and `cli.py`; settings read everywhere |

### Member 6

| Category | Details |
|---|---|
| Member | Full name: `NOT PROVIDED` (Member 6) |
| Role | Streamlit app and session handling, timing instrumentation and benchmarks, test infrastructure and reports, documentation merge and submission pack |
| Primary files | `app.py`, `src/ui/__init__.py`, `src/ui/logic.py`, `src/timing.py`, `pytest.ini`, `tests/__init__.py`, `tests/conftest.py` (**SHARED**), `README.md` (**SHARED**, merge owner), `docs/final_audit.md`, `docs/performance.md` (to be created), `logs/samples/README.md`, `logs/samples/live_qwen2.5-3b_agent_runs.jsonl`, the 13 files in `logs/test_runs/` (append-only; see section 3), `AUDIT_PROGRESS_RECOVERY.md`, `TEAM_WORK_DISTRIBUTION.md`, `TEAM_FILE_OWNERSHIP.md`, `TEAM_INTEGRATION_PLAN.md`, `INDIVIDUAL_TASK_CARDS.md` |
| Secondary files | `docs/architecture.md` - `## 3b. Timing instrumentation` and `## 5. Streamlit interaction` (requests to M4 otherwise) |
| Tests owned | `tests/test_ui_app.py`, `tests/test_ui_logic.py`, `tests/test_timing_and_performance.py`, `tests/test_hermetic.py`, `tests/test_sample_log.py` |
| Expected deliverables | Full-suite result with Neo4j up (currently UNKNOWN); live battery results and `docs/performance.md`; real-browser test of the app (two sessions, duplicate submit, clarification, service check); merged README; final submission pack |
| Dependencies | All members (README sections, scenarios, spans); M4 for the `AdvisorAgent`/`AgentResult` contract; M5 for configuration |
| Integration points | Calls `AdvisorAgent` (`ask`, `reset`, `awaiting_clarification`, `warm_up`), reads `AgentResult` fields (`status`, `response`, `iterations`, `tool_calls`, `log`, `state`, `timings`, `timing_summary`); `timing.span` / `timing.record` used by every tool and by `graph.py` |

## 3. Complete file index (every non-ignored file has exactly one primary owner)

Legend: **LEAD** = merge requires the team lead's approval (the lead is not named, see section 0). **SHARED** = see section 4.

### 3.1 Source code
| Path | Owner | Notes |
|---|---|---|
| `src/__init__.py` | M5 | empty package marker |
| `src/config.py` | M5 | SHARED (new settings by request); read by every module |
| `src/schemas.py` | M5 | SHARED, **frozen contract**; change needs M1+M2+M3+M4 agreement and LEAD |
| `src/logging_utils.py` | M5 | iteration log entry format; consumers M4, M6 |
| `src/timing.py` | M6 | span schema frozen; other members only call `timing.span` / `timing.record` |
| `src/tools/__init__.py` | M5 | empty package marker |
| `src/tools/oulad_data.py` | M1 | |
| `src/tools/oulad_ml_tool.py` | M1 | |
| `src/tools/rag_loader.py` | M2 | |
| `src/tools/rag_tool.py` | M2 | |
| `src/tools/graph_tool.py` | M3 | |
| `src/agent/__init__.py` | M4 | public exports `AdvisorAgent`, `AgentResult`, `AgentConfigError` |
| `src/agent/state.py` | M4 | SHARED (new state fields need M5 + M6 sign-off); read by `final.py`, `graph.py`, `cli.py`, `ui/logic.py` |
| `src/agent/prompts.py` | M4 | tool owners request wording changes for their tool line |
| `src/agent/graph.py` | M4 | **no other member edits this file** |
| `src/agent/cli.py` | M4 | |
| `src/agent/tools.py` | M5 | **SHARED** (zones in section 4) |
| `src/agent/final.py` | M5 | **SHARED** (zones in section 4) |
| `src/agent/llm.py` | M5 | |
| `src/ui/__init__.py` | M6 | |
| `src/ui/logic.py` | M6 | |
| `app.py` | M6 | |

### 3.2 Scripts
| Path | Owner |
|---|---|
| `scripts/train_oulad_model.py` | M1 |
| `scripts/ingest_docs.py` | M2 |
| `scripts/seed_graph.py` | M3 |
| `scripts/chat_agent.py` | M4 |

### 3.3 Data and artifacts
| Path | Owner | Notes |
|---|---|---|
| `models/oulad_early.joblib`, `models/oulad_midterm.joblib`, `models/oulad_metrics.json` | M1 | **LEAD**: replaced only after a documented retraining |
| `data/docs/*` (7 files, listed in M2's table) | M2 | **LEAD**: adding or changing a document needs the source stated and the threshold re-checked |
| `data/graph/sample_graph.cypher` | M3 | **LEAD**: content changes need a review of counts and tests |
| `data/raw/`, `data/processed/` (ignored) | M1 | local download and cache; never committed |
| `chroma_db/` (ignored) | M2 | rebuilt by script; never edited by hand |
| `archive/uci_ml/*` (7 files) | M1 | frozen history |

### 3.4 Tests
| Path | Owner | Notes |
|---|---|---|
| `tests/__init__.py` | M6 | |
| `tests/conftest.py` | M6 | **SHARED**: M5 may edit only `_hermetic_llm_settings`; categories lists edited by M6 only |
| `tests/oulad_fixtures.py` | M1 | also imported by `test_agent_integration.py` (read-only for M5) |
| `tests/rag_helpers.py` | M2 | also imported by `test_agent_integration.py` and `test_rag_relevance.py` |
| `tests/agent_helpers.py` | M4 | **SHARED helper** imported by 11 test files; additive changes only |
| `tests/test_oulad_data.py`, `test_oulad_ml_tool.py`, `test_shipped_models.py`, `test_architecture.py` | M1 | `test_architecture.py` guards that no active code uses `archive/uci_ml` |
| `tests/test_rag_loader.py`, `test_rag_tool.py`, `test_rag_relevance.py`, `test_chroma_rebuild.py` | M2 | |
| `tests/test_graph_tool.py` | M3 | needs Neo4j for about 49 of its 140 cases |
| `tests/test_agent.py`, `test_agent_reliability.py`, `test_architecture_doc.py` | M4 | |
| `tests/test_agent_integration.py` | M5 | **SHARED** (zones in section 4) |
| `tests/test_grounding.py`, `test_llm_providers.py`, `test_ollama_provider.py`, `test_foundation.py`, `test_sanity.py` | M5 | |
| `tests/test_ui_app.py`, `test_ui_logic.py`, `test_timing_and_performance.py`, `test_hermetic.py`, `test_sample_log.py` | M6 | |

### 3.5 Configuration and infrastructure
| Path | Owner | Notes |
|---|---|---|
| `docker-compose.yml` | M5 | **SHARED** with M3 (Neo4j service) and M4 (Ollama profile), **LEAD** |
| `.env.example` | M5 | **LEAD**; the real `.env` is local and never read, shared or committed |
| `requirements.txt`, `requirements-lock.txt` | M5 | **LEAD**: any change re-runs the full suite |
| `.gitignore` | M5 | **LEAD** |
| `pytest.ini` | M6 | markers; M5 consulted |

### 3.6 Documentation and evidence
| Path | Owner | Notes |
|---|---|---|
| `CLAUDE.md` | LEAD | project rules; no member edits it |
| `README.md` | M6 | **SHARED**, heading zones in section 4, **LEAD** approves the final merge |
| `docs/architecture.md` | M4 | **SHARED** zones: `## 3b` and `## 5` by M6, `## 4` and `## 6` content by M5 (all via M4's merge) |
| `docs/oulad_dataset_inspection.md` | M1 | |
| `docs/final_audit.md` | M6 | **LEAD**; members send their rows |
| `docs/performance.md` | M6 | **does not exist yet** (referenced by `docs/architecture.md`, `tests/test_rag_relevance.py`, `tests/test_timing_and_performance.py`) |
| `logs/samples/README.md`, `logs/samples/live_qwen2.5-3b_agent_runs.jsonl` | M6 | guarded by `tests/test_sample_log.py`; edits need a new real run |
| `logs/test_runs/phase2_oulad_pytest.log`, `phase2_final_pytest.log`, `phase3_rag_pytest.log`, `phase4_graph_pytest.log`, `phase5_agent_pytest.log`, `phase6_ui_pytest.log`, `phase7_audit_pytest.log`, `phase8_gemini_provider_pytest.log`, `phase9_hermetic_pytest.log`, `phase10_ollama_pytest.log`, `phase11_reliability_pytest.log`, `phase12_completion_pytest.log`, `phase13_categories_pytest.log` | M6 | **append-only evidence**: existing logs are never edited or deleted; new runs add a new file |
| `AUDIT_PROGRESS_RECOVERY.md`, `TEAM_WORK_DISTRIBUTION.md`, `TEAM_FILE_OWNERSHIP.md`, `TEAM_INTEGRATION_PLAN.md`, `INDIVIDUAL_TASK_CARDS.md` | M6 | **LEAD** approves changes |

## 4. SHARED files: one primary owner, exact zones, conditions

A "zone" is a named function, class or heading. Editing outside your zone is not allowed; ask the primary owner.

| Shared file | Primary owner | Who may edit what | Conditions |
|---|---|---|---|
| `src/agent/tools.py` | M5 | **M1**: class `PredictArgs`, closure `ml()`, `ungrounded_ml_args`. **M2**: class `SearchArgs`, closure `rag()`. **M3**: class `GraphArgs`, closures `graph()` / `graph_query()`, `with_prerequisite_edges`, `MAX_EDGE_TOPICS`, `TOPIC_QUERIES`, `GRAPH_QUERY_TYPES`, `VALID_EXAMPLES` entry of the graph tool. **M5**: everything else (`ToolConfig`, `ToolSpec`, `build_tools` descriptions registry, `run_tool`, `validation_error`, `error_kind`, `CORRECTABLE_ERRORS`, `ASK_ERRORS`, `compact_for_llm`, `redact_input`, `summarize_output`, `ASK_TOOL`/`AskArgs`) | A zone owner opens a short pull request; M5 reviews within 24 h; after any change the owner runs `tests/test_agent.py`, `tests/test_agent_reliability.py`, `tests/test_grounding.py` and the zone's own tool tests |
| `src/agent/final.py` | M5 | **M1**: ML branch of `evidence_lines` and the ML block of `note_lines`. **M2**: RAG branch of `evidence_lines`, `_snippet`, `_supports`, RAG notes. **M3**: `_graph_line`. **M5**: `unsupported_claims`, `assemble_final`, remaining notes, constants | Same pull-request rule; `tests/test_grounding.py` must pass |
| `src/config.py` | M5 | Anyone proposes a new setting by request; M5 adds it with a default, `.env.example` entry and (if needed) a pin in `tests/conftest.py::_hermetic_llm_settings` | A setting without a default and a test pin is rejected |
| `src/schemas.py` | M5 | Nobody (frozen) | Change only with M1+M2+M3+M4 agreement and LEAD approval |
| `src/agent/state.py` | M4 | M5 and M6 may request fields | A new field also needs a mention in `docs/architecture.md` (the test `test_every_state_field_is_documented` enforces it) |
| `docker-compose.yml` | M5 | M3: `neo4j` service; M4: `ollama` service and its profile | LEAD approval; never remove volumes, never `docker compose down -v` |
| `tests/conftest.py` | M6 | M5: `_hermetic_llm_settings` only | A change must not weaken the network block or the category counting |
| `tests/agent_helpers.py` | M4 | Everyone may **add** helpers; nobody changes existing helper behaviour | Imported by `test_agent`, `test_agent_reliability`, `test_agent_integration`, `test_architecture_doc`, `test_grounding`, `test_llm_providers`, `test_ollama_provider`, `test_shipped_models`, `test_timing_and_performance`, `test_ui_app`, `test_ui_logic` (11 files); run those files after a change |
| `tests/test_agent_integration.py` | M5 | Zones by function: **M1** `test_early_scenario_is_selected...`, `test_midterm_scenario...`, `test_only_one_midterm_field...`, `test_explicit_scenario_is_respected...`, `test_invalid_module_is_a_tool_error...`, `test_agent_prediction_equals_the_tool_called_directly`; **M2** `test_rag_results_keep_their_source_metadata`, `test_rag_failure_is_reported_when_the_collection_is_missing`; **M3** `test_graph_results_keep_relationship_context`, `test_every_graph_query_type_works_through_the_agent`, `test_unknown_topic_error_and_suggestions_reach_the_model`, `test_unavailable_neo4j_does_not_stop_the_other_tools`, `test_raw_cypher_cannot_be_sent_through_the_agent`, `test_a_subject_name_in_a_topic_query_...`, `test_topics_covered_by_a_real_subject_...`; **M4**: the `test_cli_*` functions; **M5**: `test_end_to_end_multi_tool_conversation` and the fixtures | Needs Neo4j up for the graph and end-to-end tests |
| `README.md` | M6 | By heading: **M1** `## ML tool` ... `### Archived: UCI implementation`; **M2** `## RAG tool` ... `### Limitations`; **M3** `## Graph tool` ... `### Limitations`; **M4** `## Agent` intro, `### State`, `### Decisions...`, `### Reliability tuning...`, `### Command-line interface`, agent `### Limitations`; **M5** `## Prerequisites`, `## Setup from a clean checkout`, agent `### Configuration`, `### Logging`, `### Tool results and grounded answers`, `### Local LLM with Ollama (Docker)`, `## Configuration`; **M6** `## Operating guide`, `### Start everything`, `### Tests`, `## Web interface`, `## Verify`, `## Layout` | Edit only your headings; M6 merges; commands must be tested on Windows PowerShell before they are written |
| `docs/architecture.md` | M4 | M6: `## 3b`, `## 5`; M5: content of `## 4` and `## 6` (through M4's merge) | `tests/test_architecture_doc.py` must pass |

Shared interfaces (contracts) are listed with their key names in `TEAM_INTEGRATION_PLAN.md`.

## 5. Files with no owner or special handling
- None of the tracked or untracked-not-ignored files is without an owner (checked against the tree in section 1).
- `.env` (local, ignored): every developer has their own; **nobody reads, pastes or commits it**.
- `.claude/` (ignored): tool worktrees; not part of the project; the LEAD decides whether it stays on disk.
- Generated and ignored (`chroma_db/`, `data/processed/`, `logs/agent_runs.jsonl`, `logs/agent_timings.jsonl`, `.pytest_cache/`, `__pycache__`): produced by commands, owned by whoever runs them.

## 6. Differences from `TEAM_WORK_DISTRIBUTION.md` (the only ones)
| Item | Before | Now | Reason |
|---|---|---|---|
| `tests/test_architecture.py` | M6 | **M1** | it guards the archived UCI experiment, an ML artifact |
| `tests/test_hermetic.py`, `tests/test_sample_log.py` | M5 | **M6** | they test `conftest.py` behaviour and `logs/samples/`, both M6 files |
| `tests/test_foundation.py`, `tests/test_sanity.py` | M6 / M5 | **M5** | they test `schemas.py`, `logging_utils.py`, `config.py` and imports (M5 files) |
| `docs/architecture.md` zones | M4 only | M4 primary with M5/M6 zones | sections 3b, 4, 5, 6 describe their components |
| Shared-file zones | described in prose | exact function/class/heading zones | needed for conflict-free work |
