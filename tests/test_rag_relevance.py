"""Retrieval QUALITY, not just retrieval success: a search always returns the nearest passages, so each one is checked
against a relevance threshold calibrated for the embedding model.

OFFLINE / MIXED: the threshold logic and the filtering are tested with a fake embedder (no model). The calibration itself
is REAL: it re-measures the labelled queries with the real MiniLM model and the real sample documents, and fails with
instructions if the model is not cached (never silently skipped).
"""
import pytest
from chromadb.api.client import SharedSystemClient

from src import config
from src.agent.final import assemble_final
from src.agent.tools import RAG_TOOL
from src.tools import rag_tool as rag
from tests.rag_helpers import HashingEmbedder

MINILM = "sentence-transformers/all-MiniLM-L6-v2"

# (query, acceptable top-1 sources or None = any document is acceptable). Copied from the calibration run.
COVERED = [
    ("How can I manage my study time?", {"time_management_and_planning.md", "focus_breaks_and_sleep.md"}),
    ("tips to stop procrastinating", {"motivation_and_procrastination.md"}),
    ("how should I prepare for an exam", {"exam_preparation.md"}),
    ("how does sleep affect memory", {"focus_breaks_and_sleep.md"}),
    ("what is spaced repetition", {"active_recall_and_spaced_repetition.md"}),
    ("how to take good notes while reading", {"active_reading_and_note_taking.md"}),
    ("staying on track in an online course", {"staying_on_track_online_courses.txt"}),
    ("study strategies for students who are struggling academically", None),
    ("how to stay focused when studying", {"focus_breaks_and_sleep.md"}),
    ("what is the Cornell note taking method", {"active_reading_and_note_taking.md"}),
    ("how can I improve my motivation to study", {"motivation_and_procrastination.md"}),
    ("should I take breaks while studying", {"focus_breaks_and_sleep.md"}),
    ("how do I make a weekly study plan", {"time_management_and_planning.md"}),
    ("active recall techniques", {"active_recall_and_spaced_repetition.md"}),
    ("academic struggle strategies", None),
    ("study strategies", None),
    ("time management tips", {"time_management_and_planning.md"}),
    ("why do I forget what I read", None),
]
NOT_COVERED = [
    "Tell me about Pandas DataFrames", "How do I write a Python for loop?", "What is the capital of France?",
    "Explain how neural networks work", "What is the OULAD dataset?", "how to cook pasta", "stock market investment advice",
    "How do I install NumPy?", "what are Neo4j constraints", "Explain linear regression", "the history of Rome",
    "football world cup winners", "Python Programming learning resources", "prerequisites of Machine Learning Concepts",
    "Pandas DataFrames", "how to fix a flat bicycle tire", "who won the 2018 Nobel prize in physics", "SQL join syntax",
]


# ---------------------------------------------------------------- the threshold itself (offline)
def test_the_threshold_is_calibrated_per_model_and_unknown_models_are_not_filtered():
    assert rag.relevance_threshold(MINILM) == rag.CALIBRATED_MIN_SIMILARITY[MINILM] == 0.36
    assert rag.relevance_threshold("some-other-model") is None
    assert rag.relevance_threshold("some-other-model", 0.5) == 0.5                 # an explicit value always applies
    assert rag.relevance_threshold(MINILM, 0) is None and rag.relevance_threshold(MINILM, None) is None   # 0/None = off


def test_the_setting_overrides_the_calibrated_value(monkeypatch):
    monkeypatch.setattr(config, "RAG_MIN_SIMILARITY", "0.5")
    assert rag.relevance_threshold(MINILM) == 0.5 and rag.relevance_threshold("other") == 0.5
    monkeypatch.setattr(config, "RAG_MIN_SIMILARITY", "0")
    assert rag.relevance_threshold(MINILM) is None


# ---------------------------------------------------------------- filtering with a fake embedder (MIXED)
@pytest.fixture()
def fake_db(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "sleep.md").write_text("# Sleep\n\n" + " ".join(["Sleep consolidates memory so keep a regular bedtime."] * 8), encoding="utf-8")
    (docs / "plans.md").write_text("# Plans\n\n" + " ".join(["Use a calendar planner to schedule deadlines weekly."] * 8), encoding="utf-8")
    emb = HashingEmbedder()
    assert rag.ingest_documents(docs, collection_name="fake_docs", chroma_path=tmp_path / "db", embedder=emb, chunk_size=300, chunk_overlap=40)["status"] == "ok"
    yield tmp_path / "db", emb
    SharedSystemClient.clear_system_cache()


def search(db, emb, q, **kw):
    return rag.search_knowledge_base(q, top_k=4, collection_name="fake_docs", chroma_path=db, embedder=emb, **kw)["data"]


def test_without_a_calibrated_threshold_nothing_is_filtered_and_the_flag_says_so(fake_db):
    d = search(*fake_db, "sleep memory bedtime")
    assert d["relevance_checked"] is False and d["min_similarity"] is None and d["sufficient"] is True
    assert d["results"] and d["below_threshold"] == []


def test_passages_below_the_threshold_are_listed_without_text_and_are_not_results(fake_db):
    d = search(*fake_db, "sleep memory bedtime", min_similarity=0.5)
    assert d["relevance_checked"] is True and d["results"] and all(r["similarity"] >= 0.5 for r in d["results"])
    assert d["below_threshold"] and all(set(b) == {"source", "chunk_id", "similarity"} and b["similarity"] < 0.5 for b in d["below_threshold"])
    assert d["best_similarity"] == d["results"][0]["similarity"] and "note" not in d


def test_when_nothing_is_relevant_the_search_says_so_instead_of_returning_passages(fake_db):
    d = search(*fake_db, "sleep memory bedtime", min_similarity=0.999)
    assert d["results"] == [] and d["sufficient"] is False and "does not appear to contain" in d["note"]
    assert d["below_threshold"]                                                # the traceable ids of what was rejected remain


def test_an_insufficient_search_is_not_evidence_and_the_answer_says_the_knowledge_base_lacks_it(fake_db):
    from src.schemas import ok
    data = search(*fake_db, "sleep memory bedtime", min_similarity=0.999)
    rec = {"iteration": 1, "tool": RAG_TOOL, "args": {"query": "pandas"}, "result": ok(data)}
    out = assemble_final("Pandas DataFrames are tables.", {"tool_results": [rec], "messages": [], "max_iterations": 5})
    assert "Evidence (from tools)" not in out and "Document:" not in out
    assert "does not appear to contain information on this question" in out
    assert "No tool returned a usable result" in out                          # nothing backs the answer


# ---------------------------------------------------------------- calibration with the REAL model (REAL)
@pytest.fixture(scope="module")
def real_index(tmp_path_factory):
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = isinstance(try_to_load_from_cache(MINILM, "config.json"), str)
    except Exception:
        cached = False
    if not cached:
        pytest.fail(f"{MINILM} is not in the local Hugging Face cache. Run `python scripts/ingest_docs.py` once with internet "
                    "access (about 87 MB), then run the tests again.")
    db = tmp_path_factory.mktemp("relevance") / "chroma"
    emb = rag.default_embedder(MINILM)
    r = rag.ingest_documents(config.DOCS_DIR, collection_name="calib", chroma_path=db, embedder=emb)
    assert r["status"] == "ok", r["error"]
    yield db, emb
    SharedSystemClient.clear_system_cache()


def best(real_index, q):
    db, emb = real_index
    d = rag.search_knowledge_base(q, top_k=3, collection_name="calib", chroma_path=db, embedder=emb, min_similarity=0)["data"]
    return d["results"][0]


def test_every_covered_question_is_above_and_every_uncovered_question_below_the_threshold(real_index):
    thr = rag.CALIBRATED_MIN_SIMILARITY[MINILM]
    covered = {q: best(real_index, q)["similarity"] for q, _ in COVERED}
    uncovered = {q: best(real_index, q)["similarity"] for q in NOT_COVERED}
    assert min(covered.values()) >= thr, {q: s for q, s in covered.items() if s < thr}
    assert max(uncovered.values()) < thr, {q: s for q, s in uncovered.items() if s >= thr}
    margin = min(covered.values()) - max(uncovered.values())
    assert margin > 0.03, f"the gap between covered and uncovered questions shrank to {margin:.3f}; recalibrate (docs/performance.md)"


def test_the_best_passage_of_a_covered_question_comes_from_a_sensible_document(real_index):
    hits = [best(real_index, q)["source"] in ok_src for q, ok_src in COVERED if ok_src]
    assert sum(hits) / len(hits) >= 0.85, f"only {sum(hits)} of {len(hits)} covered questions found the expected document first"


def test_an_uncovered_question_returns_no_evidence_through_the_real_tool(real_index):
    db, emb = real_index
    d = rag.search_knowledge_base("Tell me about Pandas DataFrames", top_k=4, collection_name="calib", chroma_path=db, embedder=emb)["data"]
    assert d["sufficient"] is False and d["results"] == [] and d["relevance_checked"] is True and len(d["below_threshold"]) == 4
    assert d["best_similarity"] < d["min_similarity"] == 0.36
    # a covered question keeps its document names and passage ids (traceability)
    c = rag.search_knowledge_base("how does sleep affect memory", top_k=4, collection_name="calib", chroma_path=db, embedder=emb)["data"]
    assert c["sufficient"] is True and all(r["source"] and r["chunk_id"] and r["text"] for r in c["results"])
