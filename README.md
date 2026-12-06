# Student Performance Advisor — Agentic AI

A LangGraph agent that helps students understand and improve their academic performance using three independent tools: an ML regression model, a ChromaDB RAG store, and a Neo4j knowledge graph.

> **Status:** all phases are implemented and audited (see `docs/final_audit.md`). Architecture diagrams: `docs/architecture.md`. Project rules: `CLAUDE.md`.

## Prerequisites
- Python 3.11 and Docker Desktop (for Neo4j).
- An **LLM** to chat with the agent: a local **Ollama** model (default, `qwen2.5:3b`, no API key; see "Local LLM with Ollama"), or optionally an **Anthropic** or **Google Gemini** API key (`LLM_PROVIDER=anthropic` / `gemini`). The tools, the tests and the app's start-up screen do not need an LLM. A Claude Pro / claude.ai subscription does not include Anthropic API access.
- About 1 GB of free disk space (the OULAD dataset is 450 MB uncompressed; the embedding model is 87 MB).

## Setup from a clean checkout (Windows PowerShell)
```powershell
# 1. Environment (versions are pinned in requirements.txt; requirements-lock.txt is the full freeze)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configuration: copy, then edit .env (set NEO4J_PASSWORD and LLM_PROVIDER; for ollama nothing else is needed, for
#    anthropic/gemini add that provider's key; never commit .env)
copy .env.example .env

# 3. Neo4j (waits until healthy), then load the sample graph
docker compose up -d
.\.venv\Scripts\python.exe scripts/seed_graph.py

# 3b. Local LLM (the default provider). Optional service: not started by the plain `docker compose up -d` above.
#     The one-time model download is about 1.9 GB. Stop it later with: docker compose stop ollama
docker compose up -d ollama
docker exec -it student-advisor-ollama ollama pull qwen2.5:3b

# 4. Study-document index (downloads the 87 MB embedding model on first use)
.\.venv\Scripts\python.exe scripts/ingest_docs.py

# 5. OULAD dataset, only needed to retrain the models (trained models are already in models/)
New-Item -ItemType Directory -Force data\raw\oulad | Out-Null
curl.exe -L -o anonymisedData.zip https://ndownloader.figshare.com/files/8606371
(Get-FileHash anonymisedData.zip -Algorithm MD5).Hash      # must be 7412686FD77CF0E0EE1E8C3E9B354308
Expand-Archive anonymisedData.zip -DestinationPath data\raw\oulad ; Remove-Item anonymisedData.zip
.\.venv\Scripts\python.exe scripts/train_oulad_model.py

# 6. Verify, then run
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m streamlit run app.py          # web UI (or: scripts/chat_agent.py for the CLI)
```

## Operating guide

### Fresh clone: what is included and what you must build
| Item | In the repository? | How to get it |
|---|---|---|
| Source code, tests, test logs (`logs/test_runs/`) | yes | `git clone` |
| Trained ML models `models/oulad_early.joblib`, `oulad_midterm.joblib`, `oulad_metrics.json` (3 MB) | **yes** | nothing to do; retrain only with `scripts/train_oulad_model.py` (needs the OULAD download) |
| Study documents `data/docs/` (7 files) and graph seed `data/graph/sample_graph.cypher` | yes | nothing to do |
| ChromaDB vector database `chroma_db/` | **no** (git-ignored, rebuildable) | `scripts/ingest_docs.py` (below) |
| Neo4j graph | no (it lives in a Docker volume) | `docker compose up -d`, then `scripts/seed_graph.py` |
| Ollama model `qwen2.5:3b` | no (Docker volume, about 1.9 GB) | `ollama pull` (see "Local LLM with Ollama") |
| OULAD dataset (450 MB) | no | only needed to retrain (step 5 above) |
| Execution log of your own runs `logs/agent_runs.jsonl` | no (created at run time) | a real-run **sample** is in `logs/samples/` |

### Initialize ChromaDB (first-time setup)
```powershell
.\.venv\Scripts\python.exe scripts/ingest_docs.py
```
This reads `data/docs/`, cleans and chunks the text (800 characters, 100 overlap), embeds each chunk with `sentence-transformers/all-MiniLM-L6-v2` and stores it in `chroma_db/` (collection `educational_docs`). **The first run downloads the embedding model (about 87 MB, needs internet) into the Hugging Face cache**; later runs are offline. Expected output for the sample documents: `7` documents and `19` chunks. Running it again is safe and creates no duplicates (unchanged files are reported as `unchanged`; `--reset` rebuilds only this collection).

Check that semantic search works (the query shares no keywords with the sleep document, yet it comes first):
```powershell
.\.venv\Scripts\python.exe -c "from src.tools.rag_tool import search_knowledge_base as s; r=s('why do I forget when I stay up late'); print(r['status'], [(x['source'], round(x['similarity'],2)) for x in r['data']['results']])"
```
`tests/test_chroma_rebuild.py` automates this with the real model: fresh ingestion into a temporary database, an idempotent second run, persistence across clients and semantic retrieval.

### Running the tests
```powershell
docker compose up -d                                              # Neo4j must be running for the graph tests
.\.venv\Scripts\python.exe -m pytest -q                           # everything (about 5 to 11 minutes)
.\.venv\Scripts\python.exe -m pytest -q -m real                   # only tests on real artifacts/services
.\.venv\Scripts\python.exe -m pytest -q tests/test_agent.py tests/test_agent_reliability.py tests/test_grounding.py   # fast agent tests
```
The end of every run prints a **test categories** block (real / simulated / mixed / offline / other; the latest full run: 71 / 258 / 97 / 91 / 165 = 682 passed) and, if Neo4j was down, a red warning with the exact commands to start it (the Neo4j tests are then *skipped*, and the report says so). Each file's docstring states what is real and what is simulated:

| Category | Files | What is real | What is simulated |
|---|---|---|---|
| **real** | `test_shipped_models.py` (the shipped `.joblib` models), `test_chroma_rebuild.py` (real MiniLM embeddings, real ChromaDB), and the tests in `test_graph_tool.py` that use the live Neo4j database (isolated test namespace) | the thing under test | nothing |
| **offline** | the rest of `test_graph_tool.py` (validation and error paths that need no database) | tool code | not live evidence |
| **mixed**: real tools on synthetic or fake inputs | `test_oulad_ml_tool.py` (models trained on **synthetic** OULAD-like data), `test_rag_tool.py` and `test_rag_loader.py` (ChromaDB with a **fake** hashing embedder, plus one real-embedding test), `test_agent_integration.py` (real ML, ChromaDB and Neo4j tools wired to the agent; **scripted LLM**, fake embedder, synthetic model) | tool code, ChromaDB, Neo4j | the language model, the embedder or the training data |
| **simulated**: language model | `test_agent.py`, `test_agent_reliability.py`, `test_grounding.py`, `test_llm_providers.py`, `test_ollama_provider.py` | the LangGraph workflow, validation, limits, grounding code | the LLM (scripted) and the tools (canned results) |
| Other | UI, architecture-document, sample-log and foundation tests | the code and files checked | |

No pytest test calls a real language model. Real-LLM behaviour was checked by hand with Ollama `qwen2.5:3b` (see "Reliability tuning and live results" and `docs/final_audit.md`).

### Execution logs
Every decision and tool call is appended to `logs/agent_runs.jsonl` (git-ignored; fields `timestamp`, `run_id`, `iteration`, `action`, `tool`, `tool_input`, `tool_output`, `status`, `error`, `summary`). View it with `Get-Content logs\agent_runs.jsonl -Tail 8`, with `scripts/chat_agent.py "..." -v`, or in the app under **Execution details**. A small **real-run sample** (four runs with `qwen2.5:3b`, with what was injected or canned labelled) is committed in `logs/samples/`; see `logs/samples/README.md`.

### Hardware requirements and 8 GB limits
- Python 3.11, Docker Desktop and about 5 GB of free disk space (Ollama model 1.9 GB, Neo4j image, PyTorch, OULAD only if retraining).
- **8 GB RAM is the minimum and is tight.** Windows, Docker Desktop (WSL2), Neo4j (about 0.4 GB), Ollama with `qwen2.5:3b` (about 2.5 GB) and Streamlit with PyTorch (about 1 GB) do not fit comfortably together. On the 8 GB development machine, answers took 3 to 10 minutes, generation fell to about 0.2 tokens/s under memory pressure and requests hit the 600 s timeout. Close the browser and other programs, keep only `neo4j` and `ollama` running, and warm the model up before asking questions.
- For a smooth demonstration use a machine with 16 GB RAM, or a cloud provider (`LLM_PROVIDER=anthropic` or `gemini`, which need a billed API key and were only tested with mocked clients).

### Troubleshooting
| Symptom | Fix |
|---|---|
| Neo4j tests *skipped* / graph question fails with `neo4j_unavailable` | `docker compose up -d`, wait until `docker compose ps` shows healthy, then `.\.venv\Scripts\python.exe scripts/seed_graph.py`. Docker Desktop itself must be running. |
| `NEO4J_PASSWORD` error from `docker compose` | set `NEO4J_PASSWORD` in `.env` (copy of `.env.example`) |
| `test_chroma_rebuild.py` fails with "not in the local Hugging Face cache" | run `.\.venv\Scripts\python.exe scripts/ingest_docs.py` once with internet access |
| Document search says `collection_not_found` / empty | run `scripts/ingest_docs.py` |
| "I could not get a decision from the language model (ReadTimeout)" | Ollama is slow or out of memory: check `docker stats`, close other programs, run the warm-up command, or raise `OLLAMA_TIMEOUT` |
| `model_not_trained` | `models/` is missing: restore it from the repository, or retrain with `scripts/train_oulad_model.py` |

A clean-machine installation (new PC, empty caches) has **not** been tested; the steps above were verified piecewise on the development machine.

## ML tool: Future Assessment Performance (OULAD)

### Dataset (primary)
[Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset), Kuzilek, Hlosta & Zdrahal, *Scientific Data* 4:170171 (2017), **CC BY 4.0**. Real, anonymised data: 32,593 enrolments of 28,785 students in 7 modules / 22 presentations (2013-14), 173,912 assessment submissions, 10.66M VLE click rows. One row of our training data = **one student's enrolment in one module-presentation**.

Obtain it from the figshare record (DOI 10.6084/m9.figshare.5081998, `anonymisedData.zip`, 46,750,706 bytes, MD5 `7412686fd77cf0e0ee1e8c3e9b354308`) and extract the 7 CSVs into `data/raw/oulad/`. The inspection report is in `docs/oulad_dataset_inspection.md`.

### Target: Future Assessment Performance
The **weighted mean (0-100) of the student's future TMA/CMA scores**: non-exam, non-banked, scored assessments whose due date is after the prediction day *T*, weighted by assessment weight (unweighted if all weights are 0; zero-weight assessments carry no weight in a mixed group). Late or early submission does not change which assessments count; only the due date does.

> **It is not a final course grade, and the model does not predict withdrawal or dropout.** It is trained and valid only for *eligible* enrolments: registered by *T*, not unregistered by *T*, and going on to submit at least one later scored TMA/CMA. Every prediction is a statistical estimate, labelled as such in the tool's output, never an actual result.

### Scenarios
| | **Early** (T = 0) | **Midterm** (T = 100) |
|---|---|---|
| Available information | Known before the module starts | Everything in Early, plus in-course activity and scores up to day 100 |
| Features | Prior attempts, credits, registration date, course length, IMD band, age band, education, presentation year; module, term, gender, region, disability; clicks and active days **before day 0** (15 features) | Early features plus: clicks up to day 100 (total, active days, last 28 days, 8 activity groups) and scores of assessments **due and submitted by day 100** (number due/submitted, submit rate, mean, weighted mean, last, min, average days early) (34 features) |
| Required inputs | `code_module`, `code_presentation` | the above + `n_submitted`, `score_mean` |
| Eligible enrolments | 25,319 (20,300 train / 5,019 test) | 20,148 (16,122 train / 4,026 test) |

Never used as features: `final_result`, `date_unregistration`, ids, the target, and anything dated after *T*.

### Leakage prevention
Future clicks, submissions and scores are excluded by construction. Feature assessments (due and submitted by *T*) and target assessments (due after *T*) are disjoint, so an early submission of a future assessment is never a feature. Preprocessing (imputation, scaling, encoding) is fitted on training rows only. The split is **grouped by `id_student`** (seed 42, 80/20; 23,028 train / 5,757 test students) and is identical for both scenarios. Tests perturb all future information and verify the features do not change.

### Results (held-out test set, one split)
| Scenario | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| Early | Mean baseline | 13.15 | 16.85 | 0.00 |
| Early | Linear regression | 11.78 | 15.42 | 0.16 |
| Early | **Random forest (saved)** | **11.69** | **15.32** | **0.17** |
| Midterm | Mean baseline | 13.73 | 17.25 | 0.00 |
| Midterm | Linear regression | 9.01 | 12.18 | 0.50 |
| Midterm | **Random forest (saved)** | **8.67** | **11.82** | **0.53** |

The random forest (50 trees, `max_depth` 10, `min_samples_leaf` 25) was chosen on a validation split carved from the training students only; the test set was not used for selection. Early predictions are rough (typical error about ±12 points); Midterm predictions are noticeably better.

### Training
```powershell
.\.venv\Scripts\python.exe scripts/train_oulad_model.py
```
One chunked pass over the 10.66M-row click log (cached in `data/processed/clicks_daily.pkl`), then trains a mean baseline, linear regression and a random forest per scenario (about 20 seconds).

**Artifacts** (`models/`): `oulad_early.joblib` (1.5 MB), `oulad_midterm.joblib` (1.5 MB), `oulad_metrics.json` (split details, dataset sizes, feature lists, metrics).

### Prediction (independent of the agent)
```python
from src.tools.oulad_ml_tool import predict_future_assessment

# Early: scenario auto-selected because no scores were given
predict_future_assessment({"code_module": "BBB", "code_presentation": "2014J",
                           "highest_education": "A Level or Equivalent", "studied_credits": 60})
# -> {"status": "ok", "data": {"predicted_future_assessment_performance": 73.03, "scenario": "early", ...}, "error": None}

# Midterm: n_submitted and score_mean both given -> midterm
predict_future_assessment({"code_module": "BBB", "code_presentation": "2014J",
                           "n_submitted": 3, "score_mean": 85, "n_due": 3, "clicks_total": 900})
# -> {"status": "ok", "data": {"predicted_future_assessment_performance": 73.5, "scenario": "midterm", ...}, "error": None}
```
Scenario selection: both `n_submitted` and `score_mean` -> midterm; neither -> early; only one -> `error: "missing_fields: [...]"`. An explicit `scenario="early"` or `"midterm"` is respected (midterm-only fields are then reported in `ignored_fields`). Errors use stable codes: `missing_fields`, `invalid_values`, `unknown_fields`, `invalid_input`, `model_not_trained`, `prediction_failed`. Each success carries `label` (it is a prediction), `scope_caveat`, `confidence_note`, `inputs_used`, `optional_fields_not_provided`, and the model's test metrics next to the baseline's.

### Limitations
- Conditional on the student continuing to submit work; cannot flag likely withdrawals (only 46% of eventually withdrawn students have any scored TMA/CMA).
- Open University distance-learning students from 2013-14 in 7 modules; not representative of other institutions. A presentation outside 2013-14 gives a warning.
- Early R² is only 0.17; metrics come from a single split.
- Correlation, not causation: the model's estimate is not evidence that a given behaviour causes a grade.

### Archived: UCI implementation
The first ML tool (UCI Student Performance, 395 rows, target `G3`) was replaced and is preserved unchanged in `archive/uci_ml/` (see its README). Nothing in the application imports it, and pytest does not collect it.

## RAG tool: ChromaDB knowledge base

### Architecture
```
files (.pdf .txt .md)  ->  rag_loader: load, clean, chunk  ->  Sentence Transformers (local)  ->  ChromaDB (persistent, cosine)
                                                                                                        ^
query  ->  same embedding model  ----------------------------------------------------------------- semantic top_k search
```
`src/tools/rag_loader.py` handles extraction, cleaning and chunking; `src/tools/rag_tool.py` handles embedding, ChromaDB and the public functions. Neither depends on LangChain or LangGraph. Embeddings are computed by the tool and passed to ChromaDB, so indexing and querying always use the same model. ChromaDB telemetry is disabled.

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, 256-token limit, Apache-2.0, runs on CPU), configurable with `EMBEDDING_MODEL`. It is downloaded once from the Hugging Face Hub (about 87 MB, cached under `~/.cache/huggingface`). Later loads use the cache, but by default the loader still makes a small request to the Hub to check for updates; set `HF_HUB_OFFLINE=1` to run fully offline once the model is cached (verified). No external embedding API is used.
- **Storage:** `chroma_db/` (git-ignored), collection `educational_docs` (`CHROMA_PATH`, `CHROMA_COLLECTION`). The collection records its embedding model; a different model is refused instead of mixing vectors.
- **Chunking:** 800 characters with 100 overlap by default (`CHUNK_SIZE`, `CHUNK_OVERLAP`). Breaks prefer paragraph, sentence, line, then word boundaries. PDFs are chunked page by page so the page number stays exact.
- **Metadata per chunk** (only what really exists): `source` (file name), `doc_id`, `chunk_id` (`<doc_id>:<index>`), `chunk_index`, `file_type`, `content_hash`, chunk settings, character offsets, `page` (PDF only) and `title` (Markdown front matter or first heading, PDF document title).
- **Duplicate-safe, repeatable ingestion:** chunk ids are deterministic. An unchanged file is skipped (and not re-embedded); a changed file replaces only its own chunks; other documents and other collections are never touched. `--reset` rebuilds only the configured collection.

### Sample knowledge base
`data/docs/` holds 7 short documents (study strategies, time management, active reading and notes, exam preparation, focus and sleep, motivation, staying on track in online courses). **They are sample content written for this project to demonstrate retrieval, not authoritative academic references**, and each says so at the top.

### Ingestion
```powershell
.\.venv\Scripts\python.exe scripts/ingest_docs.py               # data/docs -> chroma_db (7 documents, 19 chunks)
.\.venv\Scripts\python.exe scripts/ingest_docs.py path\to\files  # a file or a folder of .pdf/.txt/.md
.\.venv\Scripts\python.exe scripts/ingest_docs.py --reset        # rebuild only the configured collection
```
PDF support needs `pypdf` (in `requirements.txt`).

### Search (independent of the agent)
```python
from src.tools.rag_tool import search_knowledge_base, get_collection_stats

r = search_knowledge_base("how can I stop procrastinating", top_k=3)
# {"status": "ok", "data": {"query": ..., "results": [
#    {"text": "...", "source": "motivation_and_procrastination.md", "page": None,
#     "title": "Motivation and Overcoming Procrastination (Sample)", "chunk_id": "d32e85be7ac8:0000",
#     "distance": 0.247, "similarity": 0.753, "metadata": {...}}, ...]}, "error": None}
get_collection_stats()   # chunk/document counts, embedding model, per-document summary
```
`similarity = 1 - cosine distance` (higher is more similar). `page` is `None` when the source has no pages (TXT/Markdown). Error codes: `empty_query`, `invalid_query`, `invalid_top_k` (1 to 50), `collection_not_found`, `collection_empty`, `embedding_model_mismatch`, `embedding_error`, `chroma_error`; ingestion adds `path_not_found`, `unsupported_format`, `empty_document`, `no_supported_documents`, `invalid_chunk_params`, `ingestion_failed`. A search on a missing database does not create one.

### Limitations
- Retrieval returns the most similar passages even when none is truly relevant: there is no relevance cut-off, so callers should look at `similarity` (the agent must not present a weak match as an answer).
- The small embedding model works best on English; PDFs need extractable text (scanned images are not OCR'd and are reported as `empty_document`).
- Character-based chunks can split a table or list awkwardly; no re-ranking or hybrid keyword search.
- Open the database only through this tool: ChromaDB refuses two different client settings for one path in the same process.
- The sample documents are demonstration content only.

## Graph tool: Neo4j knowledge graph

Answers structured educational relationship questions (what must I learn first? what does this unlock? which resources? what does a course cover?) with real, parameterized Cypher. Independent of LangChain/LangGraph; every function returns the `{status, data, error}` envelope.

### Graph schema
```
(Course)-[:HAS_SUBJECT]->(Subject)-[:CONTAINS_TOPIC]->(Topic)
(Topic)-[:PREREQUISITE_OF]->(Topic)          A -> B : learn A before B
(Topic)-[:RELATED_TO]->(Topic)               stored once, queried as undirected
(Topic)-[:TEACHES]->(Skill)
(Topic)-[:RECOMMENDS {rank}]->(LearningResource)      rank 1 = primary resource
```
| Node | Key properties |
|---|---|
| `Course` | id, name, level, description |
| `Subject` | id, name, description |
| `Topic` | id, name, difficulty (1-5), description |
| `Skill` | id, name, description |
| `LearningResource` | id, name, type (tutorial / reading / exercise / project), level, estimated_hours |

Every node also has `uid` (unique, `<namespace>|<id>`, enforced by a uniqueness constraint), `namespace`, `name_key` (lower-case name used for lookups) and `sample = true`. Ids are stable slugs with a type prefix, e.g. `topic-ml-concepts`; topics can be referenced by name (case-insensitive) or id.

**Sample data: demonstration content, not an authoritative curriculum.** `data/graph/sample_graph.cypher` seeds 2 courses, 7 subjects (Python, SQL and databases, statistics, linear algebra, machine learning, neural networks, data engineering), 51 topics, 10 skills and 50 placeholder learning resources: **120 nodes and 247 relationships** (7 HAS_SUBJECT, 51 CONTAINS_TOPIC, 67 PREREQUISITE_OF, 11 RELATED_TO, 53 TEACHES, 58 RECOMMENDS). Resource titles are placeholders ("Sample Tutorial: ...") without URLs. The prerequisite graph is acyclic (checked at seed time).

### Namespaces (isolation)
Neo4j Community has a single user database, so every node carries a `namespace` property and every query filters on it. The sample graph lives in `edu_sample` (`GRAPH_NAMESPACE`); the tests use throw-away `test_<random>` namespaces and never touch it. `--reset` deletes only the chosen namespace.

### Connection configuration
Read from `.env` (see `.env.example`): `NEO4J_URI` (default `bolt://localhost:7687`), `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` (default `neo4j`), `GRAPH_NAMESPACE`. Nothing is hardcoded. The driver is created lazily, verified once and closed at exit. Errors are structured: `invalid_config`, `neo4j_unavailable` (not running; hint to run `docker compose up -d`), `neo4j_auth_failed`, `neo4j_error`. The password is never printed or included in an error.

### Seeding (idempotent)
```powershell
docker compose up -d                                     # Neo4j (Community 5.x), wait until healthy
.\.venv\Scripts\python.exe scripts/seed_graph.py          # constraints + MERGE seed into edu_sample
.\.venv\Scripts\python.exe scripts/seed_graph.py --reset  # rebuild only the edu_sample namespace
```
The seed script only uses `MERGE`, so running it again creates no duplicates (verified: second run created 0 nodes and 0 relationships). The data statements run in one transaction, so a failed seed leaves nothing half-written. The same file can be pasted into `cypher-shell` after `:param ns => 'edu_sample'`.

### Functions and examples
```python
from src.tools.graph_tool import (find_prerequisites, find_dependent_topics, find_related_topics,
    find_learning_resources, find_topics_covered, search_graph, get_graph_schema, initialize_graph)

find_prerequisites("Machine Learning Concepts", max_depth=3)
# data.prerequisites: [{"name": "Functions and Modules", "subject": "Python Programming", "distance": 3, "direct": False,
#   "path": ["Functions and Modules", "NumPy Arrays", "Pandas DataFrames", "Machine Learning Concepts"]}, ...,
#   {"name": "Descriptive Statistics", "distance": 1, "direct": True, ...}]   (most foundational first)
find_dependent_topics("Matrices", max_depth=1)      # what it unlocks: Linear Regression for Prediction, Multilayer Perceptrons, ...
find_related_topics("Statistical Regression")       # RELATED_TO neighbours (undirected); include_same_subject=True adds siblings
find_learning_resources("Pandas DataFrames", level="intermediate")   # ranked, with the topic's subject and skills
find_topics_covered("Applied Machine Learning (Sample)")             # a course or a subject: 23 topics across 3 subjects
search_graph("neural", node_types=["Topic", "Skill"])               # keyword search; every word must match
```
| Function | Cypher pattern |
|---|---|
| `find_prerequisites` | `(p)-[:PREREQUISITE_OF*1..6]->(t)`, shortest path per prerequisite |
| `find_dependent_topics` | `(t)-[:PREREQUISITE_OF*1..6]->(d)` |
| `find_related_topics` | `(t)-[:RELATED_TO]-(o)` (+ `CONTAINS_TOPIC` siblings) |
| `find_learning_resources` | `(t)-[:RECOMMENDS {rank}]->(r)` with optional level/type filters |
| `find_topics_covered` | `(Subject)-[:CONTAINS_TOPIC]->(t)` or `(Course)-[:HAS_SUBJECT]->(Subject)-[:CONTAINS_TOPIC]->(t)` |
| `search_graph`, `get_graph_schema`, `initialize_graph` | keyword match; counts by label/type; constraints + seed |

Errors use stable codes, for example `topic_not_found` (with `data.suggestions`, e.g. "did you mean Perceptron?"), `scope_not_found`, `graph_not_initialized`, `empty_topic`, `invalid_topic`, `invalid_max_depth` (1 to 6), `invalid_limit`, `invalid_level`, `invalid_node_types`, `invalid_namespace`, `empty_query`.

### Safety
Only predefined queries run; user text is passed as Cypher parameters and never concatenated into a query (a test scans the source for string-built Cypher, and live tests run injection payloads). Node labels come from a whitelist. Traversal depth is validated and also capped by a constant inside every variable-length pattern; result sizes are limited.

### Limitations
- The sample graph is small, hand-written demonstration content; its prerequisites and resources are illustrative, not an official curriculum.
- Unknown topics are never guessed: partial or misspelled names return suggestions instead of a match. Search is keyword-based (no synonyms or semantic matching).
- `PREREQUISITE_OF` is topic-level only (no per-student progress); difficulty is a rough 1-5 label.
- Community edition has no separate test database, so isolation relies on namespaces. Constraints created by the seed are global but harmless (`IF NOT EXISTS`).
- Open the database through this tool; it is not a general Cypher interface.

## Agent: LangGraph Student Performance Advisor

A LangGraph workflow in which an LLM decides, at every step, whether to call a tool, ask the student a question, or answer. The three tools above are reused unchanged through thin adapters (`src/agent/tools.py`).

```
START -> decide --call_tools--> execute_tools --(iteration < 5)--> decide
           |  ^                       |
           |  +-----------------------+            (iteration = 5)
           +--ask_user--> clarify --> END           execute_tools --> finalize
           +--final_answer / limit --> finalize --> END
```

### State (`src/agent/state.py`, a `TypedDict`)
`messages` (conversation, tool calls and results), `user_request`, `iteration`, `max_iterations`, `selected_action` (`call_tools | ask_user | final_answer | limit_reached`), `pending_tool_calls`, `tool_results` (every call with its **full** `{status, data, error}` envelope), `clarification`, `final_response`, `status` (`running | needs_clarification | completed | limit_reached | error`), `execution_log`, `errors`. `serialize_state()` gives a JSON-safe view.

### Decisions, tools and the 5-iteration limit
- **The LLM decides.** The model is given four tools and a short system prompt. Nothing is hardcoded: `predict_student_performance` (ML), `search_knowledge_base` (RAG), `query_knowledge_graph` (7 predefined query types, never raw Cypher) and `ask_user`. It may call one tool, several in one decision (at most 4), none, or ask a question. Greetings and general questions use no tools.
- **`iteration` counts decisions, not tool calls.** `decide` increments it each time it asks the LLM. After `execute_tools`, a router sends the run to `finalize` once `iteration` reaches 5, so a sixth decision never happens; `decide` also refuses to run past the limit. Tools chosen in the 5th decision still run; then a forced, tool-free final answer is composed from the results, stating what is unresolved. Finishing earlier (even at decision 1) is normal.
- **Clarification** ends the run with a question. The student's answer resumes the same request with the counter carried over, so repeated questions cannot loop (a 6th reply goes straight to the forced answer). A new question after a final answer starts a fresh request (counter reset) but keeps conversation context.
- **Missing prediction inputs:** the prompt requires asking (one focused question) instead of guessing; the ML tool's own validation still decides (`missing_fields`, early vs midterm). A code guard also blocks prediction arguments that cannot come from the student's messages (module/presentation/credits not literally stated, or numbers when the student gave none) before the tool runs.
- **Failures never crash the run:** a failed, crashing, unknown or badly-parameterised tool call becomes a structured error result that is fed back to the model and reported in the answer; it is never treated as an empty success.

### Tool results and grounded answers
Tool results go back to the model as compact JSON (`tool`, `status`, `error`, `data`) that keeps RAG source/page/chunk/similarity, graph paths and distances, and the ML scenario, label and limitations. The final answer is the model's explanation **plus two sections built by code from the real results** (only successful results count as evidence; failed calls appear only in *Notes*; the notes also say when no tool result backs the answer, label the rest as the assistant's own wording, and flag a predicted score or document name in the wording that no tool returned): *Evidence (from tools)* (sources, graph relationships, prediction value) and *Notes* (always the prediction scope: **an estimate of Future Assessment Performance, not a final course grade, and does not predict withdrawal or dropout**; sample-content limitations of the graph and documents; failed tools; and, when the limit was reached, that the answer may be incomplete and what is unresolved).

### Logging
Every decision and tool call is appended to `logs/agent_runs.jsonl` and kept in `state.execution_log`: `run_id`, `iteration`, `action`, `tool`, `tool_input`, `tool_output`, `status`, `error`, `summary` (a short decision summary, not reasoning), `timestamp`. Demographic prediction inputs are masked (`<redacted>`), passages are logged as source/chunk/similarity only, and secrets are never logged.

### Configuration
The LLM provider is chosen explicitly in `.env`. **Ollama, a local model, is the default and needs no API key**; Anthropic and Gemini are optional alternatives.

| `.env` setting | **Ollama (default)** | Anthropic (optional) | Gemini (optional) |
|---|---|---|---|
| `LLM_PROVIDER` | `ollama` | `anthropic` | `gemini` |
| Connection | `OLLAMA_BASE_URL` | `ANTHROPIC_API_KEY` | `GOOGLE_API_KEY` (Google AI Studio) |
| Model | `OLLAMA_MODEL` (default `qwen2.5:3b`) | `LLM_MODEL` (default `claude-sonnet-5-5`) | `LLM_MODEL` (default `gemini-flash-latest`) |
| Library | `langchain-ollama` | `langchain-anthropic` | `langchain-google-genai` |

An empty `LLM_PROVIDER=` means `ollama`. Only the selected provider's settings are read and there is no fallback between providers (and no silent fallback to a scripted model). `LLM_MODEL` must match the cloud provider (a `claude-*` name with `LLM_PROVIDER=gemini` is rejected), and `OLLAMA_MODEL` must not be a `claude-*` or `gemini-*` name. A Claude Pro / claude.ai subscription does not include Anthropic API access; API use of Anthropic or Gemini is billed separately. `LLM_MAX_TOKENS` applies to all providers. A missing key or URL, an unknown provider, an empty or mismatched model, invalid numbers, or a missing library raises a clear configuration error before anything runs. Keys are never printed or logged, and error text from a failed model call is redacted before it is logged. Restart the app after editing `.env`. The agent code is identical for every provider (the same four tools and the same graph); only the chat model object differs.

### Local LLM with Ollama (Docker)
Ollama runs as an **optional** service in the existing `docker-compose.yml` (same Compose project and default network as Neo4j, official `ollama/ollama` image, port 11434, models kept in the named volume `ollama_data`, no GPU settings). A plain `docker compose up -d` does **not** start it, and nothing is downloaded at startup.

```powershell
docker compose up -d ollama
```
```powershell
docker exec -it student-advisor-ollama ollama pull qwen2.5:3b
```
```powershell
docker exec -it student-advisor-ollama ollama list
```
The pull is a one-time download of about 1.9 GB into the `ollama_data` volume (it survives `docker compose down`). Check that the server answers (should print `Ollama is running`):
```powershell
curl.exe http://localhost:11434/
```
**Which URL:** this app runs as Python on Windows, so use `OLLAMA_BASE_URL=http://localhost:11434` (the container publishes the port). The name `http://ollama:11434` only resolves for programs running *inside* the Docker network, not for Python on Windows. (`http://127.0.0.1:11434` is equivalent and faster on Windows: `localhost` tries IPv6 first, which adds about 3 seconds to the first request.) Then run the app as usual:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
The sidebar's **Check services** button reports whether Ollama is reachable and the model is downloaded, and gives the exact fix if not.

**Stop Ollama when you do not need it** (frees its RAM; the downloaded model is kept):
```powershell
docker compose stop ollama
```
Remove the container too with `docker compose rm -f ollama` (the model volume stays; `docker volume rm ds-project_ollama_data` would delete it). Without Docker you can instead install Ollama for Windows from ollama.com, run `ollama pull qwen2.5:3b`, and keep `OLLAMA_BASE_URL=http://localhost:11434`; that avoids the Docker VM overhead, which matters on an 8 GB machine.

**Memory on an 8 GB machine** (approximate; close other programs first):
- `qwen2.5:3b` (4-bit) needs about 2 to 2.5 GB while loaded, plus the context window (`OLLAMA_NUM_CTX=8192`, a few hundred MB). The compose file sets `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1` and `OLLAMA_KEEP_ALIVE=5m`, so only one copy is ever loaded and it is unloaded after 5 idle minutes.
- Other consumers: Docker Desktop / WSL2 itself (about 1 GB or more), Neo4j (about 0.5 to 1 GB), Streamlit with the embedding model and PyTorch (about 1 to 1.5 GB), and Windows. **If you also run PostgreSQL and Redis containers (for other projects), add roughly 0.1 to 0.3 GB each.** Running everything at once on 8 GB will cause heavy swapping or an out-of-memory error. Practical advice: stop containers you are not using (`docker compose stop`), keep only `neo4j` and `ollama` running, close the browser tabs you do not need, and lower `OLLAMA_NUM_CTX` to `4096` if memory is tight (below that the agent prompt no longer fits).
- Docker Desktop on WSL2 may be capped by `%UserProfile%\.wslconfig` (`[wsl2] memory=...`); if Ollama is killed while loading the model, raise that cap or use native Ollama for Windows.

**Warm up the model once after starting the container** (loads it into RAM so your first question does not pay for that; the reply can be ignored):
```powershell
docker exec student-advisor-ollama ollama run qwen2.5:3b "hi"
```

**Speed and compatibility:** CPU inference of a 3B model is slow (the first request also loads the model into RAM), so an answer that needs several decisions can take minutes; `OLLAMA_TIMEOUT` (default 600 s) bounds each request.

**Measured with a real `qwen2.5:3b` (8 GB machine, CPU):** see "Reliability tuning and live results" below. In short, simple questions pick the right tool, but the 3B model is unreliable on argument details, on `ask_user` and on two-part questions. Tool calling needs a model that supports it (`qwen2.5` does); `OLLAMA_NUM_CTX` must be large enough for the system prompt, the tool definitions and tool results (about 2.5k tokens of prompt before any results), otherwise Ollama truncates the prompt silently. A larger model (for example `qwen2.5:7b`, about 5 GB) would do better but does not fit comfortably in 8 GB.

### Reliability tuning and live results (qwen2.5:3b)
Prompt and schema tuning only; the model, the graph and the five-decision limit are unchanged.
- **Tool arguments:** every tool description and the prompt show the REQUIRED arguments and one valid example call (the examples are validated by a test). A bad call is rejected before any tool runs with a structured `invalid_arguments` error: `missing`, `invalid` and `unknown` fields, a `valid_example` and, when recognisable, a hint (for example "Did you mean query_type='prerequisites'?", seen live when the model put the query type into `node_types`).
- **Retries:** if the model answers in prose right after a correctable failure (`invalid_arguments`, `unknown_tool`, bad `top_k`, ...) or after `missing_fields` / `ungrounded_arguments`, the agent adds a short note ("fix the call" or "ask the student") and the model decides again. At most 2 such nudges per request, each one a normal decision that counts toward the maximum of 5; infrastructure errors and "not found" results are never retried. A failed call is never evidence: it appears only in *Notes*.
- **Clarification:** `ask_user` is described precisely and the prompt says that for a prediction only the module and presentation are required. Because the 3B model usually asks in plain text instead of calling `ask_user`, a prose reply that asks for information is accepted as a clarification when the student asked for a prediction, named no presentation and no tool has run yet. The reply resumes the same run with the decision counter kept.
- **Multi-tool plans:** the prompt says to request both tools in one decision for a two-part question, and only one tool when one suffices. Nothing forces a second tool.

**Live results (real `qwen2.5:3b`, real ML and Neo4j tools; the document search was a canned stand-in, not the real embedding pipeline):**

| Scenario | Result |
|---|---|
| A. Neo4j prerequisites question | Passed: valid `query_type`, grounded answer |
| B. Invalid arguments, then correction | Passed, but the invalid first call was **injected** by the test; the model then corrected it after one nudge (4 decisions) |
| C. Missing student information | Passed on the second run through the **prose fallback** (the model did not call `ask_user`); the first run failed before the fallback was widened |
| D. Clarification resumes the same workflow | Passed in one run (same run id, counter 1 to 3, correct prediction); in a later run the resume and prediction worked but the last decision timed out |
| E. Graph + RAG question | **Not proven.** First run: the model called only the graph tool and wrote study tips from its own knowledge. After a prompt change, two reruns timed out |
| F. ML + RAG question | Passed: both tools in one decision, grounded answer |

Mocked tests cover the logic of all six (`tests/test_agent_reliability.py`); they do not prove model behaviour.

**Known limitations of qwen2.5:3b:** it can skip the second tool of a two-part question and then answer from its own knowledge (the code-built *Evidence* shows what the tools returned, but the prose can add more); it rarely calls `ask_user` by itself; it sometimes omits a required argument; and CPU inference is very slow on 8 GB: a decision took roughly 30 s to 10 min, a full answer 3 to 10 min, and under memory pressure generation fell to about 0.2 tokens/s and requests hit the 600 s timeout (a timeout shows as "could not get a decision from the language model"). Close Streamlit and other programs you do not need before a long run.

```text
# Ollama (.env)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
```

```text
# Gemini example (.env)
LLM_PROVIDER=gemini
GOOGLE_API_KEY=<your key>
LLM_MODEL=
```

**Gemini-specific notes (offline analysis; not yet tested against the live API):** Gemini drops `additionalProperties` and numeric bounds (such as `max_depth` 1-6) from the tool declarations, so the agent's own argument validation is what enforces them (a bad value comes back to the model as a structured error and costs one decision). Optional fields are sent as nullable; enums are preserved. Free-tier rate limits (HTTP 429) can interrupt multi-step runs of up to five decisions plus tool calls. After a clarification the message history contains two consecutive user turns (a tool result, then the student's reply), which the API is expected to accept but which should be checked in the first live run. Behaviour differs between models, so the tool-selection checks in `docs/final_audit.md` should be repeated per provider. Neo4j must be running (`docker compose up -d`) for graph questions; the ML models and the Chroma index must exist (`scripts/train_oulad_model.py`, `scripts/ingest_docs.py`, `scripts/seed_graph.py`).

### Start everything (Windows PowerShell, from the project folder)
```powershell
docker compose up -d
```
```powershell
docker compose up -d ollama
```
```powershell
docker exec student-advisor-ollama ollama run qwen2.5:3b "hi"
```
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
The first starts Neo4j, the second Ollama (after the one-time `ollama pull qwen2.5:3b` above), the third warms the model, the last opens http://localhost:8501. One-time data setup, if not done yet: `scripts/train_oulad_model.py`, `scripts/ingest_docs.py`, `scripts/seed_graph.py`.

### Command-line interface
```powershell
.\.venv\Scripts\python.exe scripts/chat_agent.py                      # interactive chat ('new' resets, 'quit' exits)
.\.venv\Scripts\python.exe scripts/chat_agent.py "What should I learn before machine learning?" -v   # one question + execution log
```
It shows clarification questions, accepts follow-up answers, prints the final answer, and ends with a usage line such as `[decisions 3/5 | status: completed | tools: predict_student_performance[ok], search_knowledge_base[ok]]`.

### Tests
The suite never calls a paid API: a scripted fake chat model drives decisions, with canned tool doubles (using the real argument schemas) and with the real ML, RAG and Neo4j tools on isolated test data. Mutation checks confirmed the tests fail if the iteration cap or the invented-values guard is broken. See **Operating guide > Running the tests** for which tests use real artifacts (shipped models, real embeddings, real Neo4j) and which are simulated. `tests/test_grounding.py` covers unsupported claims, failed tools, missing and mixed evidence; `tests/test_architecture_doc.py` checks that `docs/architecture.md` matches the compiled graph.

### Limitations
- Answer quality depends on the configured model; tool selection and the wording of the explanation are the model's. The code guarantees the cap, the evidence and caveat sections, error handling and the invented-input guard, not the model's prose.
- Only a subset of the ML tool's inputs is exposed to the model (no per-activity click counts); results are only as good as the sample graph/documents.
- Conversation memory is in process only (last 3 exchanges); nothing is persisted between runs apart from the log.
- The test suite uses a scripted model and never calls an API. Live checks exist only for Ollama `qwen2.5:3b` (see the table above); Anthropic and Gemini have not been run live.

## Web interface (Streamlit)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py      # opens http://localhost:8501
```
A chat interface over the same LangGraph agent (`AdvisorAgent`); it contains no agent or tool logic. Everything testable lives in `src/ui/logic.py`, and `app.py` only renders it.

**Requirements to run it:** `LLM_PROVIDER=ollama` (default, no key; Ollama running with the model pulled) or, optionally, a cloud provider and its key (`ANTHROPIC_API_KEY` or `GOOGLE_API_KEY`, optionally `LLM_MODEL`) in `.env`; restart the app after editing `.env`. For full functionality also: Neo4j running with the graph loaded (`docker compose up -d`, `python scripts/seed_graph.py`), the document index (`python scripts/ingest_docs.py`) and the prediction models (`python scripts/train_oulad_model.py`). The sidebar's **Check services** button reports which of these are ready and how to fix the others (it shows whether settings exist, never their values). Without an API key the app still opens and explains what to do.

**Features**
- Chat history with a loading indicator while the agent works, a **New conversation** button, and student-friendly error messages.
- **Clarifications:** when the agent asks a question it appears as a normal assistant message, with a banner saying the next message answers it and *continues the same request*. The reply goes to the same `agent.ask()` call, which resumes the request with the decision counter and context preserved; the UI never resets the agent in the middle of a request.
- **Execution details** (an expander under each answer): decisions used out of 5, each tool with its input and status, retrieved document sources (file, page, passage id, similarity), knowledge-graph relationships, and the prediction scenario and value. It shows no model reasoning, prompts or secrets, and failed tools show only an error code.
- Clickable **example questions**, a permanent **prediction-limitations** box (an estimate of Future Assessment Performance, not a final grade, no withdrawal prediction), and notices wherever the sample documents or sample graph are used.
- **Actionable errors** for a missing API key, Neo4j not running or empty, a missing document index, missing model files, an embedding model that cannot be loaded, a rejected API key or rate limit, and unexpected agent errors. Messages say what to run or change; they never include passwords, keys, connection details or stack traces (those go to the terminal log).

**Session handling:** state lives in Streamlit's `session_state` (one conversation per browser session; a page reload starts a new one). Sending is two-phase: a message is queued and the page re-rendered with the chat box, example buttons and *New conversation* disabled; only then is the agent run once, and its reply is stored before anything else happens. Double submits, double clicks and clicks during a run are ignored. Memory is **not** persisted: it is lost when the page is closed or the app restarts.

**Limitations:** conversations are in memory only and cannot be resumed after a restart; the UI is single-user-per-session with no login; a long agent run blocks that session's input until it finishes (no cancel button); answers come from the configured LLM, so their wording varies.

## Verify
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```
Neo4j must be running (`docker compose up -d`) or the graph tests are skipped. The suite is **hermetic** (`tests/conftest.py`): whatever your `.env` contains, tests run with the default provider and empty API keys, connections to anything but this machine are refused, and Hugging Face is forced offline. So running the tests can never call a paid API or use your keys. Logs of test runs are kept in `logs/test_runs/`.

## Layout
```
src/config.py            env-based settings
src/schemas.py           common tool result envelope {status, data, error}
src/logging_utils.py     console + JSONL execution logging
src/tools/oulad_data.py  OULAD feature/target construction, chunked click aggregation, student split
src/tools/oulad_ml_tool.py   train_models(), predict_future_assessment()
src/tools/rag_loader.py  document loading, cleaning, chunking
src/tools/rag_tool.py    ChromaDB ingestion and semantic search
src/tools/graph_tool.py  Neo4j knowledge-graph queries
data/docs/               sample educational documents (demonstration content)
data/graph/sample_graph.cypher   idempotent Cypher seed (demonstration content)
scripts/ingest_docs.py, scripts/seed_graph.py
src/agent/               LangGraph agent: state, graph, tool adapters, grounding, CLI
scripts/chat_agent.py    command-line chat with the agent
app.py                   Streamlit chat interface (streamlit run app.py)
src/ui/logic.py          UI state, submit protocol, result/error presentation (no Streamlit import)
scripts/train_oulad_model.py
tests/                   pytest suite
archive/uci_ml/          archived first ML tool (not part of the application)
docs/oulad_dataset_inspection.md
```

## Configuration
All secrets come from `.env` (git-ignored). See `.env.example`.
#
