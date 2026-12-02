"""RAG tool: ingestion, duplicate safety, retrieval, validation, errors, persistence.

Uses a deterministic local embedder and a temporary ChromaDB directory: no model download,
no network, no external API.
"""
import importlib.util
import subprocess
import sys

import chromadb
import pytest
from chromadb.api.client import SharedSystemClient

from src.tools import rag_tool as rag
from tests.rag_helpers import BrokenEmbedder, HashingEmbedder, make_pdf

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
COLL = "test_docs"

DOCS = {
    "sleep_memory.md": ("---\ntitle: Sleep and Memory\n---\n# Sleep and Memory\n\n"
                        + " ".join(["Sleep consolidates memory overnight, so a regular bedtime and enough hours of sleep "
                                    "help you remember what you studied."] * 8)),
    "time_planning.txt": " ".join(["Use a calendar planner to schedule deadlines and use timeboxing to limit "
                                   "each task to a fixed block of time."] * 8),
    "flashcards.md": ("# Flashcards\n\n" + " ".join(["Flashcards support active recall and spaced repetition: "
                                                       "answer each card from memory before flipping it."] * 8)),
}


@pytest.fixture(autouse=True)
def _release_chroma():
    yield
    SharedSystemClient.clear_system_cache()      # let Windows delete the temp database files


@pytest.fixture()
def emb():
    return HashingEmbedder()


@pytest.fixture()
def corpus(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    for name, text in DOCS.items():
        (d / name).write_text(text, encoding="utf-8")
    return d


@pytest.fixture()
def db(tmp_path):
    return tmp_path / "chroma"


def ingest(corpus, db, emb, **kw):
    return rag.ingest_documents(corpus, collection_name=COLL, chroma_path=db, embedder=emb,
                                chunk_size=kw.pop("chunk_size", 300), chunk_overlap=kw.pop("chunk_overlap", 40), **kw)


def search(q, db, emb, **kw):
    return rag.search_knowledge_base(q, collection_name=COLL, chroma_path=db, embedder=emb, **kw)


# ------------------------------------------------------------------ ingestion
def test_ingest_txt_and_markdown_directory(corpus, db, emb):
    r = ingest(corpus, db, emb)
    assert r["status"] == "ok" and r["error"] is None
    d = r["data"]
    assert d["n_documents"] == 3 and d["failed"] == []
    assert d["n_chunks_added"] == d["collection_total_chunks"] > 3
    assert {f["source"] for f in d["files"]} == set(DOCS)
    assert {f["status"] for f in d["files"]} == {"ingested"}
    assert d["embedding_model"] == emb.model_name


def test_single_file_ingestion(corpus, db, emb):
    r = ingest(corpus / "time_planning.txt", db, emb)
    assert r["status"] == "ok" and r["data"]["n_documents"] == 1


def test_metadata_is_preserved_and_never_fabricated(corpus, db, emb):
    ingest(corpus, db, emb)
    res = search("sleep consolidates memory", db, emb, top_k=3)["data"]["results"]
    md = next(x for x in res if x["source"] == "sleep_memory.md")
    assert md["title"] == "Sleep and Memory"
    assert md["page"] is None                                   # not a PDF: no page invented
    assert md["chunk_id"] == f"{md['doc_id']}:{md['chunk_index']:04d}"
    assert md["metadata"]["file_type"] == "md" and md["metadata"]["chunk_size"] == 300
    txt = search("calendar planner deadlines", db, emb, top_k=1)["data"]["results"][0]
    assert txt["source"] == "time_planning.txt" and txt["title"] is None and "title" not in txt["metadata"]
    fc = search("flashcards recall", db, emb, top_k=1)["data"]["results"][0]
    assert fc["title"] == "Flashcards"                           # taken from the real first heading


@pytest.mark.skipif(not importlib.util.find_spec("pypdf"), reason="pypdf not installed")
def test_pdf_ingestion_keeps_page_numbers(tmp_path, db, emb):
    d = tmp_path / "pdfs"
    d.mkdir()
    (d / "guide.pdf").write_bytes(make_pdf([["Sleep consolidates memory overnight."],
                                            ["Flashcards support active recall and spaced repetition."]],
                                           title="Study Guide"))
    r = rag.ingest_documents(d, collection_name=COLL, chroma_path=db, embedder=emb, chunk_size=300, chunk_overlap=40)
    assert r["status"] == "ok" and r["data"]["files"][0]["pages"] == 2
    top = search("flashcards active recall", db, emb, top_k=1)["data"]["results"][0]
    assert top["source"] == "guide.pdf" and top["page"] == 2 and top["title"] == "Study Guide"
    assert search("sleep memory overnight", db, emb, top_k=1)["data"]["results"][0]["page"] == 1


def test_duplicate_safe_reingestion_adds_nothing(corpus, db, emb):
    first = ingest(corpus, db, emb)["data"]
    calls = emb.calls
    second = ingest(corpus, db, emb)["data"]
    assert second["n_chunks_added"] == 0 and {f["status"] for f in second["files"]} == {"unchanged"}
    assert second["collection_total_chunks"] == first["collection_total_chunks"]
    assert emb.calls == calls                                    # unchanged files are not even re-embedded


def test_changed_file_replaces_only_its_own_chunks(corpus, db, emb):
    ingest(corpus, db, emb)
    before = rag.get_collection_stats(COLL, db)["data"]
    n_other = sum(d["n_chunks"] for d in before["documents"] if d["source"] != "flashcards.md")
    (corpus / "flashcards.md").write_text("# Flashcards\n\nShort new text about flashcards.", encoding="utf-8")
    r = ingest(corpus, db, emb)["data"]
    st = {f["source"]: f["status"] for f in r["files"]}
    assert st == {"flashcards.md": "updated", "sleep_memory.md": "unchanged", "time_planning.txt": "unchanged"}
    after = rag.get_collection_stats(COLL, db)["data"]
    fc = next(d for d in after["documents"] if d["source"] == "flashcards.md")
    assert fc["n_chunks"] == 1                                   # old chunks removed, no leftovers
    assert after["n_chunks"] == n_other + 1


def test_changing_chunk_settings_reindexes(corpus, db, emb):
    ingest(corpus, db, emb, chunk_size=300)
    r = ingest(corpus, db, emb, chunk_size=500)["data"]
    assert {f["status"] for f in r["files"]} == {"updated"}


def test_reset_only_removes_the_named_collection(corpus, db, emb):
    ingest(corpus, db, emb)
    other = rag._client(db).get_or_create_collection("unrelated_coll")
    other.upsert(ids=["k"], embeddings=[[1.0, 0.0]], documents=["keep me"])
    r = ingest(corpus, db, emb, reset=True)
    assert r["status"] == "ok" and {f["status"] for f in r["data"]["files"]} == {"ingested"}
    assert rag._client(db).get_collection("unrelated_coll").count() == 1


def test_mixed_directory_reports_failures_but_ingests_the_rest(corpus, db, emb):
    (corpus / "blank.txt").write_text("   \n  ", encoding="utf-8")
    (corpus / "table.csv").write_text("a,b", encoding="utf-8")            # ignored: not a supported suffix
    r = ingest(corpus, db, emb)
    assert r["status"] == "ok"
    assert [f["source"] for f in r["data"]["failed"]] == ["blank.txt"]
    assert r["data"]["failed"][0]["error"].startswith("empty_document")
    assert r["data"]["n_documents"] == 3


# ------------------------------------------------------------------ ingestion errors
def test_ingest_missing_path(tmp_path, db, emb):
    r = rag.ingest_documents(tmp_path / "nope", chroma_path=db, embedder=emb)
    assert r["status"] == "error" and r["error"].startswith("path_not_found")


def test_ingest_unsupported_single_file(tmp_path, db, emb):
    f = tmp_path / "data.csv"
    f.write_text("a,b", encoding="utf-8")
    r = rag.ingest_documents(f, chroma_path=db, embedder=emb)
    assert r["status"] == "error" and r["error"].startswith("unsupported_format")


def test_ingest_empty_extracted_text(tmp_path, db, emb):
    f = tmp_path / "empty.md"
    f.write_text("\n\n", encoding="utf-8")
    r = rag.ingest_documents(f, chroma_path=db, embedder=emb)
    assert r["status"] == "error" and r["error"].startswith("empty_document")


def test_ingest_directory_without_supported_files(tmp_path, db, emb):
    (tmp_path / "x.csv").write_text("a", encoding="utf-8")
    r = rag.ingest_documents(tmp_path, chroma_path=db, embedder=emb)
    assert r["status"] == "error" and r["error"].startswith("no_supported_documents")


@pytest.mark.parametrize("size,overlap", [(10, 0), (300, 300), (300, -5)])
def test_ingest_invalid_chunk_params(corpus, db, emb, size, overlap):
    r = rag.ingest_documents(corpus, chroma_path=db, embedder=emb, chunk_size=size, chunk_overlap=overlap)
    assert r["status"] == "error" and r["error"].startswith("invalid_chunk_params")


def test_embedding_failure_during_ingestion_is_a_structured_error(corpus, db):
    r = rag.ingest_documents(corpus, collection_name=COLL, chroma_path=db, embedder=BrokenEmbedder())
    assert r["status"] == "error" and r["error"].startswith("ingestion_failed")
    assert "embedding_error" in r["error"] and len(r["data"]["files"]) == 3


def test_ingest_with_a_different_embedding_model_is_refused(corpus, db, emb):
    ingest(corpus, db, emb)
    r = ingest(corpus, db, HashingEmbedder("another-model"))
    assert r["status"] == "error" and r["error"].startswith("embedding_model_mismatch")


# ------------------------------------------------------------------ search
def test_semantic_retrieval_ranks_the_relevant_document_first(corpus, db, emb):
    ingest(corpus, db, emb)
    for query, expected in [("how does sleep help me remember things", "sleep_memory.md"),
                            ("use a calendar to plan deadlines", "time_planning.txt"),
                            ("flashcards and spaced repetition", "flashcards.md")]:
        r = search(query, db, emb, top_k=3)
        assert r["status"] == "ok"
        assert r["data"]["results"][0]["source"] == expected, query


def test_result_structure_and_scores(corpus, db, emb):
    ingest(corpus, db, emb)
    d = search("sleep and memory", db, emb, top_k=4)["data"]
    assert d["query"] == "sleep and memory" and d["embedding_model"] == emb.model_name and d["score_note"]
    res = d["results"]
    for x in res:
        assert {"text", "source", "page", "title", "doc_id", "chunk_id", "distance", "similarity", "metadata"} <= set(x)
        assert x["text"] and x["similarity"] == pytest.approx(1 - x["distance"], abs=1e-4)
    dist = [x["distance"] for x in res]
    assert dist == sorted(dist)                                 # best match first


@pytest.mark.parametrize("k", [1, 2, 5])
def test_top_k_controls_result_count(corpus, db, emb, k):
    ingest(corpus, db, emb)
    assert len(search("study", db, emb, top_k=k)["data"]["results"]) == k


def test_top_k_larger_than_collection_is_clamped(corpus, db, emb):
    n = ingest(corpus, db, emb)["data"]["collection_total_chunks"]
    assert len(search("study", db, emb, top_k=50)["data"]["results"]) == n


def test_default_top_k_is_five(corpus, db, emb):
    ingest(corpus, db, emb)
    assert len(search("study", db, emb)["data"]["results"]) == 5


@pytest.mark.parametrize("q,code", [("", "empty_query"), ("   \n ", "empty_query"),
                                    (None, "invalid_query"), (42, "invalid_query"), (["a"], "invalid_query")])
def test_invalid_queries(corpus, db, emb, q, code):
    ingest(corpus, db, emb)
    r = search(q, db, emb)
    assert r["status"] == "error" and r["data"] is None and r["error"].startswith(code)


@pytest.mark.parametrize("k", [0, -1, 51, "3", 2.5, None, True])
def test_invalid_top_k(corpus, db, emb, k):
    ingest(corpus, db, emb)
    r = search("study", db, emb, top_k=k)
    assert r["status"] == "error" and r["error"].startswith("invalid_top_k")


def test_search_without_database_does_not_create_one(tmp_path, emb):
    db = tmp_path / "never_created"
    r = search("anything", db, emb)
    assert r["status"] == "error" and r["error"].startswith("collection_not_found")
    assert not db.exists()


def test_search_when_collection_is_missing(corpus, db, emb):
    ingest(corpus, db, emb)
    r = rag.search_knowledge_base("study", collection_name="other_name", chroma_path=db, embedder=emb)
    assert r["status"] == "error" and r["error"].startswith("collection_not_found")


def test_search_empty_collection(db, emb):
    rag._client(db).get_or_create_collection(COLL)
    r = search("study", db, emb)
    assert r["status"] == "error" and r["error"].startswith("collection_empty")


def test_search_with_wrong_embedding_model_is_refused(corpus, db, emb):
    ingest(corpus, db, emb)
    r = search("sleep", db, HashingEmbedder("another-model"))
    assert r["status"] == "error" and r["error"].startswith("embedding_model_mismatch")


def test_query_embedding_failure(corpus, db, emb):
    ingest(corpus, db, emb)
    bad = BrokenEmbedder()
    bad.model_name = emb.model_name                             # passes the model check, fails on encode
    r = search("sleep", db, bad)
    assert r["status"] == "error" and r["error"].startswith("embedding_error")


def test_chroma_failure_is_a_structured_error(corpus, db, emb):
    ingest(corpus, db, emb)

    class WrongDim(HashingEmbedder):
        def __init__(self):
            super().__init__(emb.model_name, dim=7)

    r = search("sleep", db, WrongDim())
    assert r["status"] == "error" and r["error"].startswith("chroma_error")


# ------------------------------------------------------------------ statistics and persistence
def test_collection_stats(corpus, db, emb):
    d = ingest(corpus, db, emb)["data"]
    s = rag.get_collection_stats(COLL, db)["data"]
    assert s["n_documents"] == 3 and s["n_chunks"] == d["collection_total_chunks"]
    assert s["embedding_model"] == emb.model_name and s["collection"] == COLL
    assert [x["source"] for x in s["documents"]] == sorted(DOCS)
    assert rag.get_collection_stats("missing_coll", db)["error"].startswith("collection_not_found")


def test_database_persists_and_reopens_in_a_new_process(corpus, db, emb):
    n = ingest(corpus, db, emb)["data"]["collection_total_chunks"]
    code = ("import chromadb,sys;"
            "c=chromadb.PersistentClient(path=sys.argv[1]).get_collection(sys.argv[2]);"
            "print(c.count(), c.metadata.get('embedding_model'))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(db), COLL], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [str(n), emb.model_name]
    SharedSystemClient.clear_system_cache()
    assert search("sleep memory", db, emb, top_k=1)["data"]["results"][0]["source"] == "sleep_memory.md"


# ------------------------------------------------------------------ real model (optional)
def _real_model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache("sentence-transformers/all-MiniLM-L6-v2", "config.json"), str)
    except Exception:
        return False


@pytest.mark.skipif(not _real_model_cached(), reason="embedding model not in the local cache")
def test_real_sentence_transformer_semantic_retrieval(corpus, db):
    e = rag.default_embedder("sentence-transformers/all-MiniLM-L6-v2")
    ingest(corpus, db, e)
    top = search("why do I forget things when I stay up all night", db, e, top_k=1)["data"]["results"][0]
    assert top["source"] == "sleep_memory.md"
