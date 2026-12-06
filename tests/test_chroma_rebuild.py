"""REAL-EMBEDDING integration test: a fresh ChromaDB is rebuilt from the project's own documents.

Uses the real SentenceTransformer model (all-MiniLM-L6-v2) and the real documents in data/docs/, in a temporary
database. It proves what a fresh clone gets after `scripts/ingest_docs.py`: the expected collection, an idempotent
re-run, persistence across clients and semantic (not keyword) retrieval.

The model must be in the local cache (the first run of scripts/ingest_docs.py downloads it, about 87 MB). If it is not,
this test FAILS with instructions instead of skipping silently. No fake embedder is used here.
"""
import pytest
from chromadb.api.client import SharedSystemClient

from src import config
from src.tools import rag_tool as rag

MODEL = config.EMBEDDING_MODEL
COLL = "rebuild_check"


def real_embedder():
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = isinstance(try_to_load_from_cache(MODEL, "config.json"), str)
    except Exception:
        cached = False
    if not cached:
        pytest.fail(f"{MODEL} is not in the local Hugging Face cache. Run `python scripts/ingest_docs.py` "
                    "once with internet access (it downloads the model, about 87 MB), then run the tests again.")
    return rag.default_embedder(MODEL)


@pytest.fixture(autouse=True)
def _release_chroma():
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture(scope="module")
def doc_files():
    files = sorted(p for p in config.DOCS_DIR.iterdir() if p.suffix in {".md", ".txt", ".pdf"})
    assert len(files) >= 7, "the sample study documents are missing from data/docs/"
    return files


def ingest(db):
    return rag.ingest_documents(config.DOCS_DIR, collection_name=COLL, chroma_path=db, embedder=real_embedder())


def test_fresh_ingestion_builds_the_expected_collection(tmp_path, doc_files):
    r = ingest(tmp_path / "chroma")
    assert r["status"] == "ok", r["error"]
    d = r["data"]
    assert d["embedding_model"] == MODEL and d["n_documents"] == len(doc_files) and not d["failed"]
    assert all(f["status"] == "ingested" for f in d["files"])
    assert d["collection_total_chunks"] == d["n_chunks_added"] >= len(doc_files)
    stats = rag.get_collection_stats(collection_name=COLL, chroma_path=tmp_path / "chroma")["data"]
    assert stats["n_documents"] == len(doc_files) and stats["n_chunks"] == d["collection_total_chunks"]
    assert stats["embedding_model"] == MODEL


def test_ingestion_is_idempotent(tmp_path):
    db = tmp_path / "chroma"
    first = ingest(db)["data"]
    second = ingest(db)["data"]
    assert second["n_chunks_added"] == 0 and all(f["status"] == "unchanged" for f in second["files"])
    assert second["collection_total_chunks"] == first["collection_total_chunks"]       # no duplicates


@pytest.mark.parametrize("query, expected_source", [
    ("why do I forget things when I stay up all night", "focus_breaks_and_sleep.md"),
    ("testing myself from memory instead of rereading my notes", "active_recall_and_spaced_repetition.md"),
    ("I keep putting off my assignments until the last minute", "motivation_and_procrastination.md"),
])
def test_semantic_retrieval_finds_the_right_document_without_shared_keywords(tmp_path, query, expected_source):
    db = tmp_path / "chroma"
    ingest(db)
    SharedSystemClient.clear_system_cache()                         # a new client: the data must come from disk
    r = rag.search_knowledge_base(query, top_k=3, collection_name=COLL, chroma_path=db, embedder=real_embedder())
    assert r["status"] == "ok"
    results = r["data"]["results"]
    assert expected_source in [x["source"] for x in results], [x["source"] for x in results]
    top = results[0]
    assert {"text", "source", "chunk_id", "similarity"} <= set(top) and 0 < top["similarity"] <= 1
    assert [x["similarity"] for x in results] == sorted((x["similarity"] for x in results), reverse=True)
