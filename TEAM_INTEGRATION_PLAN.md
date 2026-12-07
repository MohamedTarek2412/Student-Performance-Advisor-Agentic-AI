# Team integration plan - Student Performance Advisor (SPA)

Companion of `TEAM_FILE_OWNERSHIP.md` (who owns which file) and `INDIVIDUAL_TASK_CARDS.md` (what each member does).
Everything here is derived from the real imports between modules and the real contents of the shared files. Where the
repository does not tell, the item is marked **UNKNOWN / decision needed** instead of being invented.

## 1. Dependency analysis (from the actual `import` statements)

```
Layer 0  no internal imports        src/schemas.py   src/timing.py   src/config.py   src/agent/state.py   src/agent/prompts.py   src/tools/rag_loader.py
Layer 1  needs layer 0              src/logging_utils.py (config)   src/tools/oulad_data.py (config)   src/agent/llm.py (config)
Layer 2  the three tools            src/tools/oulad_ml_tool.py  (config, timing, logging_utils, schemas, oulad_data)
         (no agent imports)         src/tools/rag_tool.py       (config, timing, logging_utils, schemas, rag_loader)
                                    src/tools/graph_tool.py     (config, timing, logging_utils, schemas)
Layer 3  adapters and grounding     src/agent/tools.py  (schemas, the 3 tools)      src/agent/final.py  (state, tools constants)
Layer 4  workflow                   src/agent/graph.py  (config, timing, state, final, llm, prompts, tools, logging_utils)
                                    src/agent/cli.py    (config, state, graph, llm)
Layer 5  user interfaces            src/ui/logic.py  (config, agent, llm, state, tools constants, logging_utils, graph_tool, rag_tool)
                                    app.py (ui.logic)
Scripts  depend on one tool each    scripts/train_oulad_model.py -> oulad_ml_tool    scripts/ingest_docs.py -> rag_tool    scripts/seed_graph.py -> graph_tool    scripts/chat_agent.py -> agent.cli
```

Facts that follow from it:
- The three tools do not import each other, the agent or the UI. **M1, M2 and M3 are fully independent of one another and of
  every other member**; each can develop and test with the existing fixtures and files (the real-artifact tests need only
  the shipped models, the local `chroma_db/` or Neo4j).
- `src/agent/tools.py` is the only file that imports all three tools. It is the integration seam and the busiest shared file.
- `src/agent/graph.py` is imported by `cli.py` and `ui/logic.py` only; it is edited by M4 alone, so M5 and M6 never collide with it.
- The UI depends on the agent only through `AdvisorAgent` and `AgentResult`; `tests/test_ui_*.py` use a scripted model
  (`tests/agent_helpers.py`), so M6 does not wait for M4.
- `src/timing.py` has no dependencies; every tool and `graph.py` import it, so its span API must stay stable.

## 2. Who can work in parallel, and what really blocks

| Work | Can start now | Blocked by |
|---|---|---|
| M1 ML tool tasks, M2 RAG tasks, M3 graph tasks | yes, independently | nothing |
| M4 workflow/prompt review and the scenario set | yes (uses existing fakes and real tools) | nothing to start; live runs need a free machine (M6 coordinates) |
| M5 contract table, configuration docs, provider review | yes | M1-M3 confirmations only for the final contract table |
| M6 full-suite run, UI browser tests, benchmarks | yes | Neo4j running for the full suite; live benchmarks need free RAM |
| Changes to a tool's **result keys** | no, needs agreement first | M5 (consumers `final.py`, `compact_for_llm`, `summarize_output`) and M4 |

No artificial dependencies: nobody waits for another member's code to begin; waiting only happens when a shared contract changes.

## 3. Interfaces to agree before development (the contracts)

These are the exact names the code uses today. A change to any of them follows the rule in section 5.

1. **Tool envelope** (`src/schemas.py`, owner M5): `{"status": "ok" | "error", "data": dict | None, "error": str | None}`. An error text starts with a stable code and a colon, for example `missing_fields: [...]`.
2. **ML tool** (M1): `predict_future_assessment(features, scenario=None, model_dir=None)`. Keys consumed downstream: `predicted_future_assessment_performance`, `scenario`, `prediction_day`, `label`, `scope_caveat`, `confidence_note`, `warnings`, `inputs_used`, `required_fields`, `optional_fields_provided`, `imputed_fields`, `imputation_note`, `model_test_metrics`. Error codes: `invalid_input`, `missing_fields`, `unknown_fields`, `invalid_values`, `model_not_trained`, `prediction_failed`.
3. **RAG tool** (M2): `search_knowledge_base(query, top_k, collection_name, chroma_path, embedder, min_similarity)`. Keys consumed: `results[{source, page, title, chunk_id, similarity, text}]`, `sufficient`, `relevance_checked`, `min_similarity`, `best_similarity`, `below_threshold`, `note`. Error codes: `invalid_query`, `empty_query`, `invalid_top_k`, `collection_not_found`, `collection_empty`, `embedding_error`, `chroma_error`.
4. **Graph tool** (M3): functions `find_prerequisites`, `find_dependent_topics`, `find_related_topics`, `find_learning_resources`, `find_topics_covered`, `search_graph`, `get_graph_schema`, `find_direct_prerequisites`. Keys consumed: `topic`, `prerequisites`/`dependents`/`related`/`resources`/`topics`/`results` (lists of rows with `name`, `distance`, `path`, ...), `n_results`, `scope{type,id,name}`, `prerequisite_edges`, `prerequisite_edges_complete`, `suggestions` (in error data). Error codes: `topic_not_found`, `scope_not_found`, `neo4j_unavailable`, `invalid_config`, `neo4j_error`, `graph_error`, `invalid_include_same_subject`, `invalid_node_types`, `empty_query`.
5. **Argument schemas and registry** (`src/agent/tools.py`, owner M5): `PredictArgs`, `SearchArgs`, `GraphArgs`, `AskArgs`, `ToolSpec`, `ToolConfig`, `build_tools`; constants `ML_TOOL`, `RAG_TOOL`, `GRAPH_TOOL`, `ASK_TOOL`; error classes `CORRECTABLE_ERRORS`, `ASK_ERRORS`.
6. **Agent state and result** (owner M4): `AgentState` fields (`run_id`, `user_request`, `messages`, `iteration`, `max_iterations`, `selected_action`, `pending_tool_calls`, `ignored_calls`, `tool_results`, `clarification`, `draft_answer`, `retry_count`, `final_response`, `status`, `execution_log`, `timings`, `errors`); `AgentResult` fields (`status`, `response`, `iterations`, `tool_calls`, `log`, `state`, `timings`, `timing_summary`); `AdvisorAgent.ask / reset / awaiting_clarification / warm_up`.
7. **Iteration log entry** (`src/logging_utils.py`, owner M5): `timestamp`, `run_id`, `iteration`, `action`, `tool`, `tool_input`, `tool_output`, `status`, `error`, `summary`.
8. **Timing span** (`src/timing.py`, owner M6): `operation`, `start`, `end`, `duration_ms`, `success`, `run_id`, `detail`; span names: `request.init`, `request.total`, `llm.decision`, `llm.compose`, `agent.execute_tools`, `tool.<tool name>`, `agent.finalize`, `neo4j.query`, `embedding.generate`, `chroma.open_collection`, `chroma.retrieve`, `ml.model_load`, `ml.predict`. New names are added by the member whose code emits them, after telling M6.
9. **Settings** (`src/config.py`, owner M5): `LLM_PROVIDER`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_TEMPERATURE`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_TIMEOUT`, `LLM_MODEL`, `LLM_MAX_TOKENS`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, `GRAPH_NAMESPACE`, `CHROMA_PATH`, `CHROMA_COLLECTION`, `EMBEDDING_MODEL`, `RAG_MIN_SIMILARITY`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MODEL_DIR`, constant `MAX_ITERATIONS = 5` (must stay 5: course requirement). Known gap: `OLLAMA_KEEP_ALIVE` and `RAG_MIN_SIMILARITY` are not yet in `.env.example` / README (M5 task).
10. **Services and ports**: Neo4j `bolt://localhost:7687` (container `spa-neo4j`), Ollama `http://localhost:11434` (container `student-advisor-ollama`, compose profile `ollama`), Streamlit `8501`.

## 4. Integration sequence and gates

Each gate must pass before the next step starts. Commands are for Windows PowerShell from the project folder.

| Step | Who | What | Gate (evidence) |
|---|---|---|---|
| 0 | LEAD + M6 | Decide the branch workflow; commit the existing uncommitted work on `perf-reliability-audit` (**decision needed**: who and into which branch); `docker compose up -d` | `git status` clean on the integration branch |
| 1 | M6 | Full suite: `.\.venv\Scripts\python.exe -m pytest -v` with Neo4j up; save the log as a **new** file in `logs/test_runs/` | result recorded (the whole-suite state is UNKNOWN today) |
| 2 | M5 (+M1-M3 sign-off) | Contract table (section 3) checked against the code | table committed; M1, M2, M3 each confirm their part |
| 3 | M1, M2, M3 in parallel | Tool tasks from their cards, tools alone | each owner's test files pass: `pytest tests/test_oulad_*.py tests/test_shipped_models.py`; `pytest tests/test_rag_*.py tests/test_chroma_rebuild.py`; `pytest tests/test_graph_tool.py` (Neo4j up) |
| 4 | M5 + M4 | Agent with real tools, scripted model | `pytest tests/test_agent_integration.py tests/test_grounding.py tests/test_agent.py tests/test_agent_reliability.py` |
| 5 | M4 + M6 | Agent with the real local model: the scenario set, one request at a time | results sheet with pass/fail and timings from `AgentResult.timing_summary`; failures reported to the owner of the failing layer |
| 6 | M6 | Streamlit end to end in a browser (two sessions) | notes and screenshots; `pytest tests/test_ui_app.py tests/test_ui_logic.py` |
| 7 | M6 + all | README merge, `docs/performance.md`, `docs/final_audit.md`, submission pack | every member signs off their section; LEAD approves |
| 8 | M5 + M6 | Fresh-clone installation on a **second** machine (never done: UNKNOWN) | every README command works as written |

Parallelism: steps 3 and the preparation of 2, 5, 6 overlap; steps 4 to 8 are sequential.

## 5. Conflict-prevention rules

1. **One owner per file** (`TEAM_FILE_OWNERSHIP.md` section 3). A member edits only files and zones that name them.
2. **Branches:** one branch per member (`m1-ml`, `m2-rag`, `m3-graph`, `m4-agent`, `m5-contracts`, `m6-ui-test` are suggested names; the workflow itself is a team decision). Integration branch: the current audit branch or `main` (**decision needed**).
3. **Merge order:** M1, M2, M3 (tools) first, then M5 (contracts), then M4 (agent), then M6 (UI, docs). A shared file is merged by its primary owner.
4. **Shared-file protocol** (full zones in the ownership file): the zone owner makes the change in a small pull request that touches only the zone, M5 (or M4 for `state.py` / `agent_helpers.py`) reviews, and the zone owner has already run the tests listed for that file.
5. **Contract changes** (section 3): announce in the team channel, update the consumer files in the **same** pull request or a prepared follow-up, and run `pytest tests/test_agent.py tests/test_agent_integration.py tests/test_grounding.py tests/test_ui_logic.py`. Result-key renames are avoided; add keys instead of renaming.
6. **Protected files (LEAD approval):** `CLAUDE.md`, `src/schemas.py`, `docker-compose.yml`, `.env.example`, `requirements.txt`, `requirements-lock.txt`, `.gitignore`, `models/*`, `data/docs/*`, `data/graph/sample_graph.cypher`, `docs/final_audit.md`, the `TEAM_*` and task-card documents, `README.md` final merge.
7. **Append-only evidence:** files in `logs/test_runs/` and `logs/samples/` are never edited or deleted; a new run creates a new file.
8. **Tests:** no member weakens, skips or deletes a test to make it pass. A test that encodes behaviour that changed on purpose is changed by its owner with the reason in the commit message. A mocked or scripted test is never reported as live evidence.
9. **Data safety:** never `docker compose down -v`; never delete `neo4j_data`, `chroma_db/`, `models/`; seeding tests use throw-away namespaces; experiments with a fresh Neo4j volume use a separate compose project name. `.env` is never read, printed, shared or committed.
10. **Live model runs:** one generation at a time; only when RAM allows (the 8 GB laptops are marginal); the person running announces it so no second run starts.
11. **Rebase before review:** each member updates from the integration branch before asking for review, and reruns their test files.

## 6. Coordination points (who must talk to whom)

| Topic | Members | When |
|---|---|---|
| A tool result key or error code changes | owner of the tool, M5, M4 | before the change |
| New or changed prompt wording about a tool | tool owner proposes, M4 applies in `src/agent/prompts.py` | when needed |
| New state field | M4 with M5 and M6 | before the change |
| New setting | requester, M5 | before the change |
| New timing span | emitting member, M6 | before the change |
| A live test fails | M4 (diagnosis), then the owner of the failing layer | at the failure |
| Docker or dependency change | M5 and LEAD; M3/M4 for their services | before the change |

## 7. Milestones and acceptance

| Milestone | Content | Evidence |
|---|---|---|
| **I1** Baseline | integration branch agreed, full suite run, contracts table | log in `logs/test_runs/`, table in the repository |
| **I2** Tools verified | each tool's remaining tasks done with reports | reports and passing tool tests |
| **I3** Agent integrated | integration tests green with Neo4j, scenario set run live once | green log, results sheet |
| **I4** UI and performance | browser tests, `docs/performance.md` from measured numbers | notes, screenshots, document |
| **I5** Submission | merged README, final audit, fresh-clone install on a second machine, rehearsals | checklist in `TEAM_WORK_DISTRIBUTION.md` section 8 satisfied |

Open decisions (UNKNOWN today): the lead's name, the deadline, the Git workflow, who commits the uncommitted work, corpus and graph
content additions, a CI workflow or `CODEOWNERS`, and whether the demonstration uses the local or a cloud model.
