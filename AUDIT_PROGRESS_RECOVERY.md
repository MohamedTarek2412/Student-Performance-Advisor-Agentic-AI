# Audit progress recovery (status report only)

Written after the interruption of the "FULL PROJECT AUDIT, BUG FIXING & PERFORMANCE OPTIMIZATION" task. It records what the
repository and the session history actually show. **No application code, test or data file was changed to produce it**; this
file is the only thing created. Where something was not verified, it says so.

Branch: `perf-reliability-audit` (created from `main` before any change). One commit exists on it: `5a72652 WIP baseline`
(the subject-vs-topic fix, direct prerequisite edges, prompt tweaks). Everything after that commit is **uncommitted** (section 2).

---------------------------------------------------------------------------------------------------------------------

## 1. Progress against the 13 parts of the original instructions

| Part | Topic | Status | What exists |
|---|---|---|---|
| 1 | Project architecture (inspect before changing, baseline first) | **Partially completed** | The relevant code was read (agent graph, prompts, tools, RAG, graph tool, ML tool, UI logic). A baseline was recorded (branch + WIP commit, benchmark of generation timings). No separate architecture write-up was produced for this task. |
| 2A | Performance: Ollama and LLM | **Partially completed** | Measured per-generation load, prompt-processing and generation times (section 4). Found that prompt processing dominates and that the per-decision system-prompt note defeated the server's prompt-prefix reuse. Implemented: constant system prompt with a trailing decision note, `keep_alive` (default 30 min), shorter-answer prompt rule, `AdvisorAgent.warm_up()`. **None of these has a live before/after measurement.** CPU/GPU utilisation was only sampled with `docker stats`; the machine has no GPU. |
| 2B | Performance: LangGraph agent | **Partially completed** | Parallel execution of the tools of one decision implemented and tested (fake sleeping tools; also exercised with real tools in an integration test, below). Duplicate-call, state-copying and graph-traversal costs were not analysed. |
| 2C | Performance: Neo4j | **Partially completed** | N+1 pattern found and replaced by one Cypher query (`find_direct_prerequisites`); `neo4j.query` spans added. Driver reuse was confirmed by reading (`_DRIVERS` cache). Indexes, constraints review, timeouts and fuzzy-suggestion logic were **not** reviewed. The "Python programming" failure was diagnosed (it is a *Subject*, not a topic) and handled with a `wrong_query_type` error; the live re-run of the corrected exact-topic query was **not** done. |
| 3 | ChromaDB retrieval quality | **Partially completed** | Relevance validation implemented and calibrated on 38 labelled queries with the real model (covered 0.39-0.78, not covered 0.02-0.33, threshold 0.36, margin 0.057); tests added. Chunking, collection settings and distance metric were checked only by reading (cosine, 800/100 chunks unchanged). **Not verified live through the agent.** |
| 4 | ML prediction and input validation | **Partially completed** | Investigated: optional features were silently filled by the saved pipeline's imputers (median / most frequent). Now disclosed in the tool output, in the Evidence (inputs actually used) and in the Notes; required vs optional is stated in the prompt; model loading is cached. Model and metrics untouched. **Not verified live.** |
| 5 | Agent behaviour and conversation (scenarios A-F) | **Partially completed** | A (ambiguous topic): deterministic clarification question implemented (mocked tests only). B (subject): subject query and edges implemented (mocked + real-Neo4j tests; live run before the edges existed only). C-E existed before. F (ML+RAG) passed live in the earlier hand test, before these changes. None re-verified live after the changes. |
| 6 | Evidence and grounding | **Partially completed** | Evidence now carries excerpts from the retrieved passages, the prediction inputs used, insufficient searches are not evidence. Heuristic checks from the earlier sprint remain. Not re-verified live. |
| 7 | Streamlit and resource management | **Partially completed** | Once-per-process prewarm (ML models, Neo4j driver, embedding model, language model) and session-isolation tests (logic level). Real Streamlit server was **not** started; `st.cache_resource` was not introduced (module-level caches are used). |
| 8 | Performance instrumentation | **Completed in code, partially verified** | `src/timing.py` plus spans around request, LLM decision/compose, tool execution, each tool, Neo4j query, embedding, Chroma open/retrieve, ML load/predict, finalize. Verified by offline/simulated tests and by one manual call that showed real `neo4j.query` spans. Spans for RAG and ML were not inspected on a live run. |
| 9 | Performance targets | **Not started (as measurement)** | No post-optimisation latency exists. The thread benchmark suggests the targets are unreachable with this CPU (section 4). |
| 10 | Automated testing | **Partially completed** | New tests for most listed areas (section 3). The **full suite has not been run since the last edits.** |
| 11 | Required live tests | **Not started for the optimised code** | The battery was started and stopped before it recorded a single row. The earlier, pre-optimisation hand scenarios 1-5 exist (section 4). |
| 12 | Safety rules | **Respected so far** | Branch created first; no `docker compose down -v`; no volume, Chroma or data deletion; mutation runs restored their files (verified). |
| 13 | Final report | **Not started** | |

---------------------------------------------------------------------------------------------------------------------

## 2. Actual code changes (from `git status` / `git diff --stat`)

### 2.1 In the WIP commit `5a72652` (vs `main`; 5 files, +129/-5) - present
- `src/agent/tools.py`: `wrong_query_type` error (subject/course name used in a topic query), `TOPIC_QUERIES`, `with_prerequisite_edges` (originally one prerequisite query per topic), `wrong_query_type` added to the correctable errors.
- `src/agent/prompts.py`: subject-vs-topic sentence; "did you mean is not a result" sentence.
- `src/agent/final.py`: evidence line for `topics_covered` includes the direct prerequisites.
- `tests/test_agent_integration.py`, `tests/test_agent_reliability.py`: tests for the two features above.

### 2.2 Uncommitted since then (22 modified files, 614 insertions / 89 deletions, 3 new files) - all present in the working tree
| File | Change | Still present? |
|---|---|---|
| `src/timing.py` (new) | span collector (`collect`, `span`, `record`, `summarize`) | yes |
| `src/agent/state.py` | `timings` state field | yes |
| `src/agent/graph.py` | spans; `decide`/`execute_tools`/`finalize` wrappers; parallel tool calls (thread pool, order preserved); constant system prompt + trailing `decision_note`; unknown-topic clarification (`_unknown_topic_question`, new `execute_tools -> clarify` route); `AdvisorAgent.warm_up()`; request-level spans, `AgentResult.timings` / `timing_summary`; timing lines written to `logs/agent_timings.jsonl` | yes |
| `src/agent/prompts.py` | `decision_system_prompt` removed, replaced by `decision_note`; ML optional-field wording; "keep the answer SHORT" rule; "sufficient is false" rule | yes |
| `src/agent/llm.py` | `keep_alive` passed to `ChatOllama`; `_keep_alive()` validator | yes |
| `src/agent/final.py` | `_supports()` (a search with no relevant passage is not evidence); passage excerpts in Evidence; prediction inputs line; imputed-fields note; no-relevant-passage note | yes |
| `src/agent/tools.py` | edges now use one query; compact view keeps the new ML fields | yes |
| `src/tools/graph_tool.py` | `find_direct_prerequisites` (one Cypher query); `neo4j.query` span in `_read` | yes |
| `src/tools/rag_tool.py` | relevance threshold (`CALIBRATED_MIN_SIMILARITY`, `relevance_threshold`), new result fields (`sufficient`, `below_threshold`, ...), spans | yes |
| `src/tools/oulad_ml_tool.py` | cached model loading keyed by path/mtime/size; spans; `required_fields`, `optional_fields_provided`, `imputed_fields`, `imputation_note` | yes |
| `src/config.py` | `OLLAMA_KEEP_ALIVE` (default 30m), `RAG_MIN_SIMILARITY` | yes |
| `src/ui/logic.py`, `app.py` | `prewarm_resources` (once per process, background thread), `ensure_agent(..., prewarm=True)` in the app | yes |
| `docs/architecture.md` | state list, unknown-topic route, constant prompt, timing section, grounding bullets | yes |
| `.gitignore` | `logs/agent_timings.jsonl` | yes |
| Tests | `tests/agent_helpers.py` (`without_notes`), `conftest.py` (pins, categories), `test_agent.py`, `test_agent_integration.py`, `test_agent_reliability.py`, `test_graph_tool.py`, `test_ollama_provider.py`, `test_shipped_models.py` edited; `test_rag_relevance.py`, `test_timing_and_performance.py` new | yes |

### 2.3 Replaced or reverted
- The first version of the prerequisite edges (one `find_prerequisites` call per topic, about 3 queries each) was **replaced** by the single-query version; tests were rewritten accordingly.
- The eight mutation edits (sequential tools, note in the system prompt, no relevance filter, no unknown-topic question, no imputation note, insufficient search as evidence, no `keep_alive`, timing mixed into the iteration log) were **reverted automatically**; I re-checked that each original line is present and each mutation marker is absent, and that the modules import.
- Existing tests whose subject changed on purpose were edited, not deleted: they now read the decision note from the last message instead of the system prompt, ignore agent notes in history checks, expect `keep_alive`, use a non-topic error for the "recovered failure" test, and expect a clarification for an unknown topic with similar names.

### 2.4 Incomplete or possibly inconsistent
- `docs/performance.md` is **referenced** (in `docs/architecture.md` line 89, in the failure message of `tests/test_rag_relevance.py` and in the docstring of `tests/test_timing_and_performance.py`) but **does not exist**.
- `README.md`, `.env.example` and `docs/final_audit.md` do **not** mention `OLLAMA_KEEP_ALIVE`, `RAG_MIN_SIMILARITY`, relevance validation, timing instrumentation, prewarm or the `logs/agent_timings.jsonl` file.
- `tests/test_agent_integration.py::test_unknown_topic_error_and_suggestions_reach_the_model` (real Neo4j) was edited and has **not been run since the edit**.
- `AdvisorAgent.warm_up()` and `prewarm_resources` have only been run against scripted/fake objects, never against the real model or in Streamlit.
- The relevance threshold was calibrated on only 38 queries and a gap of 0.057; this is a calibration, not a guarantee.
- Nothing was committed after `5a72652`; the work exists only in the working tree.

---------------------------------------------------------------------------------------------------------------------

## 3. Test execution history (each run separate; only runs I actually executed)

Context before the audit task (not part of it): the last complete suite before these changes was **682 passed, 0 failed, 0 skipped in 160.20 s** (`logs/test_runs/phase13_categories_pytest.log`).

| # | Command (abridged) | Passed | Failed | Errors | Skipped | Duration |
|---|---|---|---|---|---|---|
| 1 | `pytest tests/test_agent_reliability.py tests/test_agent_integration.py -k "subject or genuinely or unknown_topic"` (before the audit prompt; WIP features) | 4 | 0 | 0 | 0 | 79.65 s (63 deselected) |
| 2 | same files, `-k "edge or subject or topics_covered or every_graph_query"` | 10 | 0 | 0 | 0 | 92.42 s (72 deselected) |
| 3 | `pytest tests/test_graph_tool.py tests/test_agent_reliability.py tests/test_agent_integration.py -k "direct_prerequisites or edge or subject or topics_covered"` (after the one-query edges) | 16 | 0 | 0 | 0 | 39.12 s (198 deselected) |
| 4 | `pytest tests -q -x --deselect tests/test_chroma_rebuild.py -k "not real_sentence"` (stopped at the first failure) | 9 | 1 | 0 | 0 | 23.98 s (6 deselected) |
| 5 | `pytest tests -q --deselect tests/test_chroma_rebuild.py` (**the only whole-suite run after the performance changes**) | 665 | **22** | 0 | 0 | 183.02 s (5 deselected) |
| 6 | `pytest tests/test_agent.py tests/test_ui_app.py tests/test_ui_logic.py` (after moving timing lines to their own file) | 129 | 6 | 0 | 0 | 13.85 s |
| 7 | `pytest tests/test_agent.py tests/test_agent_reliability.py tests/test_grounding.py` (after test updates) | 113 | 0 | 0 | 0 | 6.35 s |
| 8 | `pytest tests/test_ollama_provider.py` (before updating 3 tests) | not recorded | 3 (as listed in run 5) | - | - | not recorded |
| 9 | `pytest tests/test_ollama_provider.py` (after updating) | 72 | 0 | 0 | 0 | 15.92 s |
| 10 | `pytest tests/test_architecture_doc.py` (after the doc update) | 3 | 0 | 0 | 0 | 4.62 s |
| 11 | `pytest tests/test_timing_and_performance.py` (new) | 27 | 0 | 0 | 0 | 3.84 s |
| 12 | `pytest tests/test_rag_relevance.py` (new, first run: wrong collection name in my fixture) | 5 | 0 | 4 | 0 | 14.27 s |
| 13 | same, after fixing the fixture | 9 | 0 | 0 | 0 | 27.38 s |
| 14 | `pytest tests/test_agent_reliability.py tests/test_shipped_models.py` (after adding the unknown-topic and ML tests) | 71 | 0 | 0 | 0 | 8.24 s |
| 15 | eight targeted mutation runs (`-x`, one file group each) | 8 of 8 mutations were caught: each run stopped on a `FAILED` in the named test (the remaining tests of each run were not executed because of `-x`) | - | - | - | 5-9 s each |

What run 5's 22 failures were, and what happened to them: tests that read the old per-decision system note, counted all agent notes, expected the not-found suggestions to reach a second decision, expected exact client arguments, or counted log actions; plus `test_every_state_field_is_documented` (the `timings` field was undocumented). After runs 6-10 these are fixed, **except that I never re-ran the full suite to prove the final state.** Files whose tests were last run before later edits: `tests/test_agent_integration.py` (edited after run 3/5), `tests/test_ui_*` (last run in run 6, before the `conftest` pin edit).

**The correct current statement is: whole-suite status after the last edits is UNKNOWN.**

---------------------------------------------------------------------------------------------------------------------

## 4. Performance work

Machine (measured): Intel Core i5-1335U (12 threads), Docker VM with 12 CPUs and 3.9 GB RAM, `qwen2.5:3b` (2.4 GB loaded), no GPU. Host RAM was often under 1 GB free.

### 4.1 Baseline measurements (code before the performance changes; real model, real tools)
| Run | Total | Generations (wall / prompt tokens / prompt processing / generated tokens / speed) |
|---|---|---|
| Neo4j question, **cold** (model unloaded) | 168.0 s | decision 1: 80.8 s (load 19.6 s, 1994 tokens, **54.8 s**, 32 tokens at 5.1 tok/s); decision 2: 79.6 s (2349 tokens, **55.5 s**, 113 tokens at 4.8 tok/s) |
| same question again (identical prompts) | 34.7 s | 7.3 s + 27.0 s; prompt processing 0.19 s and 0.17 s (identical prompt fully reused); generation 5.4 and 4.5 tok/s |
| new question "topics depend on Python Basics" (warm model) | 110.8 s | decision 1: 16.8 s (prompt processing **4.25 s**); decision 2: 91.5 s (prompt processing **22.9 s**, 177 tokens at 2.6 tok/s) |
| new question "prerequisites of Neural Networks" (warm model, a failed call then a retry) | 146.8 s, 3 decisions | prompt processing 1.0 s / 10.0 s / **66.8 s**; generated 32 / 60 / 204 tokens at 4.9 / 4.0 / 4.8 tok/s |

Number of model generations per request observed: **2** for a single-tool question, **3-4** when a retry or a clarification was involved (one generation per decision; no other model calls unless the forced composition happens).

Earlier hand scenarios (before any of these changes; durations as recorded): 1 ML only 1551 s, 2 RAG only 722 s, 3 Neo4j only 486 s, 4 ML+RAG 1667 s, 5 Graph+RAG 2237 s (4 decisions). Scenarios 6 and 7 were never run. These were taken under severe memory pressure on the 8 GB machine.

Diagnosis from these numbers (evidence, not yet a verified fix): the first decision of a new question processes only its new tokens (1-4 s) because the system prompt and tool definitions are identical, but later decisions processed 10-67 s because the system prompt changed ("Decision N of 5" sat inside it, before the tool definitions), so the server could not reuse its cached prefix. Generation is 3-7 tok/s, so every 100 generated tokens cost 15-30 s.

### 4.2 Instrumentation implemented
`src/timing.py` and the spans listed in Part 8 (section 1). Requests return `AgentResult.timings` and `timing_summary`; `logs/agent_timings.jsonl` gets one line per request. Verified by 27 simulated/offline tests and one real `neo4j.query` span check; **not** verified on a live request.

### 4.3 Thread benchmark (completed, `scratchpad/thread_bench.py`, 64 generated tokens, two runs each; first run of each includes ~5-7 s of prompt processing)
default 6.4 / 7.8 tok/s; 4 threads 5.5 / 7.4; 6 threads 7.2 / 7.1; 8 threads 7.0 / 6.1; **12 threads 3.6 / 3.1**. No setting beat the default clearly, so no thread option was added. The ceiling for this model on this CPU is about 7 tokens/s.

### 4.4 Before/after improvements
**None measured.** No latency number exists for the optimised code. The only improvement that is actually demonstrated is structural: the system prompt is byte-identical between decisions (test), the N+1 became one query (real-Neo4j test counts exactly one `_read`), and parallel tools overlap (test with sleeping fake tools: about 0.4 s instead of 0.8 s).

### 4.5 Unfinished
The live battery (`live_battery.py`: two cold starts, then the 11 required scenarios, repeated for medians) never recorded a row. Not done: cold vs warm comparison of the new code, per-scenario timings, median over repetitions, tool-failure-and-recovery live test, a `docs/performance.md`.

---------------------------------------------------------------------------------------------------------------------

## 5. Outstanding problems

- **RAG:** relevance validation exists but is unverified through the live agent; the calibration margin is small (0.057); a covered question phrased unusually could fall below 0.36 and be reported as "not in the knowledge base". Ingestion itself works (7 documents, 19 chunks, idempotent). The query the model builds (for example "Python Programming learning resources") is still chosen by the 3B model.
- **Neo4j:** query-count fix verified on the real database; the live Graph+RAG scenario with the subject fix was observed once (4 decisions, both tools succeeded) *before* the edges existed. Exact-topic (`Python Basics`) live result not verified. Constraints/indexes, timeouts and suggestion quality not reviewed.
- **ML validation:** imputation is now disclosed; whether the 3B model asks for optional fields or maps "Male"/"No" correctly after the prompt change is not verified (it did map them correctly in the earlier hand run). The earlier question "were optional fields defaulted silently" is answered: yes, by the saved pipeline's imputers, previously without telling the user.
- **Clarification and grounding:** unknown-topic clarification is only tested with scripted tools and one real-Neo4j test that has not been run since its edit. The model's own wording can still contain unsupported statements; the code-built sections are the guarantee.
- **Parallel execution:** tested with fake sleeping tools and, indirectly, with real tools in `test_end_to_end_multi_tool_conversation` (it passed in run 5, three tools in one decision). Not measured live; thread safety of the shared embedding model under two simultaneous searches is assumed, not tested.
- **Streamlit:** prewarm and session isolation tested at logic level only; no real Streamlit session; the first user request may still collide with a running warm-up (the server serialises requests).
- **Documentation:** missing `docs/performance.md`; README/.env.example/final-audit not updated for the new settings and behaviour.
- **Full test suite:** not re-run after the last edits.

---------------------------------------------------------------------------------------------------------------------

## 6. Current safety status (checked just now)

- **Processes:** no `python.exe`/`pytest.exe` process is running. The live battery and its wait loops were stopped; the Ollama container is idle (0% CPU).
- **Containers:** `spa-neo4j` and `student-advisor-ollama` are up and healthy (not restarted by me during this check).
- **Partially modified files:** none found. All eight mutation edits were reverted and verified. The working tree contains only the intended edits listed in section 2; none of them is half-written (every touched module imports).
- **Databases:** nothing is writing. Neo4j contains one namespace, `edu_sample`, with 120 nodes and 247 relationships (Course 2, Subject 7, Topic 51, Skill 10, LearningResource 50; PREREQUISITE_OF 67, RECOMMENDS 58, TEACHES 53, RELATED_TO 11, HAS_SUBJECT 7, CONTAINS_TOPIC 51) and no leftover `test_*` namespaces. ChromaDB `educational_docs`: 7 documents, 19 chunks, model all-MiniLM-L6-v2. Models: `oulad_early.joblib`, `oulad_midterm.joblib`, `oulad_metrics.json` present, byte-identical to git (`git status` shows them unmodified; their modification time changed on 6 December, size unchanged).
- **Persistent data intact:** yes, as far as these checks show. No volume was deleted, no `docker compose down -v` was ever run.
- **Safe to continue:** yes, provided you review this report first. Nothing is committed beyond `5a72652`, so a `git stash`/commit on the branch would protect the uncommitted work.

---------------------------------------------------------------------------------------------------------------------

## 7. Final progress summary

| Original requirement | Actual work completed | Evidence | Remaining work | Status |
|---|---|---|---|---|
| Reproduce problems / baseline before editing | Benchmarked generations cold and warm; read the code paths | section 4.1 numbers; `5a72652` | Baseline for RAG/ML requests and the CPU utilisation profile | Partial |
| Latency: model loading, context size, keep-alive | `keep_alive` 30 min; constant system prompt; shorter-answer rule | tests `test_keep_alive_*`, `test_the_system_prompt_and_the_message_prefix_...`; **no live timing** | Measure cold/warm after the change; verify the prefix is really reused | Fixed in code, not live-verified |
| Latency: generations per request, durations | Counted (2-4) and timed per generation | section 4.1 | Per-scenario table on the new code | Partial |
| Parallel independent tools | Thread pool, order kept, spans overlap correctly | `test_two_tools_of_one_decision_run_in_parallel_...`, mutation caught it, real 3-tool integration test passed in run 5 | Live timing; thread-safety of simultaneous searches | Fixed in code, not live-verified |
| Neo4j N+1 and query efficiency | One Cypher query for the topic edges | real-Neo4j test counts one `_read`; equals per-topic traversal | Index/constraint/timeout review; fuzzy suggestions | Fixed and verified (query count) |
| "Python programming" topic_not_found | Subject-vs-topic error plus topics_covered with edges | tests (mocked and real Neo4j) | Live re-run with the final code | Fixed in code, not live-verified |
| Graph + RAG failure investigated | Cause identified (subject used as topic); error is honest and retryable | live run before the fix; tests | Live re-run | Fixed in code, not live-verified |
| RAG relevance validation | Calibrated threshold, `sufficient` flag, filtered evidence, answer says "not in the knowledge base" | `tests/test_rag_relevance.py` (real model, 9 passed); mutation caught | Live through the agent; larger calibration set | Fixed and verified at tool level |
| ML required vs optional vs defaulted | Disclosure in output, Evidence and Notes; prompt wording; model cache | `tests/test_shipped_models.py` (real model); mutation caught | Live check of the agent's questions and mapping | Fixed in code, not live-verified |
| Ambiguous topic (scenario A) | Code-built clarification question; reply resumes the same run | simulated tests; mutation caught | Live check | Fixed in code, not live-verified |
| Evidence and grounding | Excerpts, inputs used, insufficient search is not evidence | tests | Live check; model wording still unverified | Partial |
| Streamlit resources and session isolation | Prewarm once per process; one agent per session | logic-level tests | Real Streamlit run; cache behaviour in a browser session | Partial |
| Timing instrumentation | `src/timing.py`, spans, summary, separate log file | 27 tests; one live Neo4j span check | Live request with all spans | Implemented, partly verified |
| Performance targets | Analysed against measured 3-7 tok/s | section 4.3 | Measurements on the new code; explain unreachable targets with data | Not done |
| Automated tests for all listed areas | Added most (timing, parallel, relevance, edges, ML, clarification, session) | section 3 | **Full-suite run**, real-Neo4j test re-run | Partial |
| Required live tests 1-11 | None completed on the new code | battery stopped before any row | Run them, with cold/warm and medians | Not started |
| Safety rules | Branch first, no destructive commands, data intact | sections 2.3 and 6 | Commit the work on the branch | Satisfied so far |
| Final report | - | - | Write it after the above | Not started |
