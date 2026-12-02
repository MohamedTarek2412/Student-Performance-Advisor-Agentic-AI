"""ChromaDB RAG tool: ingest educational documents and retrieve relevant passages.

Independent of LangChain/LangGraph. Public API (all return the {status, data, error} envelope):
    ingest_documents(path, ...)         load -> clean -> chunk -> embed -> upsert (repeatable)
    search_knowledge_base(query, ...)   semantic top_k retrieval with source metadata
    get_collection_stats(...)           chunk/document counts and per-document summary

Design notes
  * Embeddings are computed here (local Sentence Transformers model, configurable) and passed to
    ChromaDB, so the same model is used for indexing and querying. The model name is stored in
    the collection metadata; a different model is refused rather than silently mixed.
  * Ingestion is duplicate-safe: chunk ids are deterministic ("<doc_id>:<chunk_index>"); an
    unchanged file (same bytes, same chunk settings) is skipped, a changed file replaces only
    its own chunks. Other documents and other collections are never touched.
  * Telemetry is disabled; nothing leaves the machine except the one-time model download.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

import chromadb
from chromadb.config import Settings

from src import config
from src.logging_utils import get_logger
from src.schemas import ToolResult, error, ok
from src.tools import rag_loader as rl

logger = get_logger(__name__)

MAX_TOP_K = 50
EMBED_BATCH = 64
SIMILARITY_NOTE = "similarity = 1 - cosine distance (higher is more similar, 1.0 is identical)"


class Embedder(Protocol):
    model_name: str

    def __call__(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Local Sentence Transformers model, loaded lazily on first use."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # heavy import, kept lazy
            logger.info("loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vecs = self._load().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return vecs.tolist()


_DEFAULT_EMBEDDERS: dict[str, SentenceTransformerEmbedder] = {}


def default_embedder(model_name: str | None = None) -> SentenceTransformerEmbedder:
    name = model_name or config.EMBEDDING_MODEL
    if name not in _DEFAULT_EMBEDDERS:
        _DEFAULT_EMBEDDERS[name] = SentenceTransformerEmbedder(name)
    return _DEFAULT_EMBEDDERS[name]


def _client(chroma_path: Path | str | None) -> Any:
    path = Path(chroma_path or config.CHROMA_PATH)
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def _embed(embedder: Embedder, texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        out.extend(embedder(texts[i:i + EMBED_BATCH]))
    return out


def _model_mismatch(collection: Any, embedder: Embedder) -> str | None:
    stored = (collection.metadata or {}).get("embedding_model")
    if stored and stored != embedder.model_name:
        return (f"embedding_model_mismatch: collection '{collection.name}' was built with '{stored}' but the "
                f"current model is '{embedder.model_name}'. Re-ingest with reset=True or use the same model.")
    return None


# ----------------------------------------------------------------------------- ingestion
def ingest_documents(
    path: Path | str | None = None,
    collection_name: str | None = None,
    chroma_path: Path | str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embedder: Embedder | None = None,
    reset: bool = False,
) -> ToolResult:
    """Ingest a file or a directory of .pdf/.txt/.md documents into the ChromaDB collection.

    `reset=True` first deletes ONLY the named collection (explicit opt-in); other collections
    in the same database are never touched.
    """
    path = Path(path or config.DOCS_DIR)
    name = collection_name or config.CHROMA_COLLECTION
    size = config.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    try:
        rl.chunk_text("x", size, overlap)  # validates the parameters
    except ValueError as exc:
        return error(f"invalid_chunk_params: {exc}")

    try:
        files = rl.find_documents(path)
    except rl.DocumentError as exc:
        return error(f"{exc.code}: {exc}")
    if not files:
        return error(f"no_supported_documents: no {sorted(rl.SUPPORTED_SUFFIXES)} files found in {path}")

    loaded: list[rl.Document] = []
    report: list[dict[str, Any]] = []
    for f in files:
        try:
            loaded.append(rl.load_document(f))
        except rl.DocumentError as exc:
            logger.warning("skipping %s: %s", f.name, exc)
            report.append({"source": f.name, "status": "failed", "error": f"{exc.code}: {exc}"})
    if not loaded:
        if len(report) == 1:
            return error(report[0]["error"], {"files": report})
        return error("ingestion_failed: no document could be loaded", {"files": report})

    try:
        embedder = embedder or default_embedder()
        client = _client(chroma_path)
        if reset:
            try:
                client.delete_collection(name)
                logger.info("reset: deleted collection %s", name)
            except Exception:  # collection did not exist
                pass
        col = client.get_or_create_collection(
            name, metadata={"hnsw:space": "cosine", "embedding_model": embedder.model_name})
        mismatch = _model_mismatch(col, embedder)
        if mismatch:
            return error(mismatch)
    except Exception as exc:
        logger.exception("could not open ChromaDB collection")
        return error(f"chroma_error: {type(exc).__name__}: {exc}")

    added = 0
    for doc in loaded:
        try:
            status, n = _ingest_one(col, doc, size, overlap, embedder)
            added += n
            report.append({"source": doc.source, "doc_id": doc.doc_id, "status": status, "n_chunks": n if n else _count(col, doc.doc_id),
                           "title": doc.title, "pages": len(doc.pages) if doc.file_type == "pdf" else None})
            logger.info("ingest %s: %s (%d chunks)", doc.source, status, n)
        except Exception as exc:
            logger.exception("ingestion failed for %s", doc.source)
            kind = "embedding_error" if isinstance(exc, EmbeddingFailure) else "chroma_error"
            report.append({"source": doc.source, "status": "failed", "error": f"{kind}: {exc}"})

    ok_docs = [r for r in report if r["status"] != "failed"]
    if not ok_docs:
        return error("ingestion_failed: " + report[0]["error"], {"files": report})
    total = col.count()
    logger.info("ingest done: %d documents ok, %d failed, %d chunks added, %d in collection %s",
                len(ok_docs), len(report) - len(ok_docs), added, total, name)
    return ok({"collection": name, "chroma_path": str(Path(chroma_path or config.CHROMA_PATH)),
               "embedding_model": embedder.model_name, "chunk_size": size, "chunk_overlap": overlap,
               "n_documents": len(ok_docs), "n_chunks_added": added, "collection_total_chunks": total,
               "files": report, "failed": [r for r in report if r["status"] == "failed"]})


class EmbeddingFailure(Exception):
    pass


def _count(col: Any, doc_id: str) -> int:
    return len(col.get(where={"doc_id": doc_id}, include=[])["ids"])


def _ingest_one(col: Any, doc: rl.Document, size: int, overlap: int, embedder: Embedder) -> tuple[str, int]:
    """Return (status, chunks_written). Status: ingested | updated | unchanged."""
    existing = col.get(where={"doc_id": doc.doc_id}, include=["metadatas"])
    status = "ingested"
    if existing["ids"]:
        same = all(m.get("content_hash") == doc.content_hash and m.get("chunk_size") == size
                   and m.get("chunk_overlap") == overlap for m in existing["metadatas"])
        if same:
            return "unchanged", 0
        col.delete(where={"doc_id": doc.doc_id})   # replace only this document's chunks
        status = "updated"
    chunks = rl.chunk_document(doc, size, overlap)
    try:
        vectors = _embed(embedder, [c.text for c in chunks])
    except Exception as exc:
        raise EmbeddingFailure(f"{type(exc).__name__}: {exc}") from exc
    ids, metas = [], []
    for c in chunks:
        cid = f"{doc.doc_id}:{c.index:04d}"
        meta: dict[str, Any] = {"source": doc.source, "doc_id": doc.doc_id, "chunk_id": cid,
                                "chunk_index": c.index, "file_type": doc.file_type,
                                "content_hash": doc.content_hash, "chunk_size": size,
                                "chunk_overlap": overlap, "char_start": c.char_start, "char_end": c.char_end}
        if c.page is not None:
            meta["page"] = c.page
        if doc.title:
            meta["title"] = doc.title
        ids.append(cid)
        metas.append(meta)
    col.upsert(ids=ids, embeddings=vectors, documents=[c.text for c in chunks], metadatas=metas)
    return status, len(chunks)


# ----------------------------------------------------------------------------- search
def _open_collection(name: str, chroma_path: Path | str | None) -> tuple[Any | None, ToolResult | None]:
    path = Path(chroma_path or config.CHROMA_PATH)
    if not path.exists():
        return None, error(f"collection_not_found: no ChromaDB database at {path}; run scripts/ingest_docs.py")
    try:
        client = _client(path)
        return client.get_collection(name), None
    except Exception as exc:
        if type(exc).__name__ in ("NotFoundError", "InvalidCollectionException") or "does not exist" in str(exc):
            return None, error(f"collection_not_found: collection '{name}' does not exist; run scripts/ingest_docs.py")
        logger.exception("could not open collection")
        return None, error(f"chroma_error: {type(exc).__name__}: {exc}")


def search_knowledge_base(
    query: str,
    top_k: int = 5,
    collection_name: str | None = None,
    chroma_path: Path | str | None = None,
    embedder: Embedder | None = None,
) -> ToolResult:
    """Semantic search. Returns the top_k most similar chunks with their source metadata."""
    if not isinstance(query, str):
        return error("invalid_query: query must be a string")
    if not query.strip():
        return error("empty_query: query must not be empty")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        return error(f"invalid_top_k: top_k must be an integer between 1 and {MAX_TOP_K}")

    name = collection_name or config.CHROMA_COLLECTION
    col, err = _open_collection(name, chroma_path)
    if err:
        return err
    try:
        n_chunks = col.count()
        if n_chunks == 0:
            return error(f"collection_empty: collection '{name}' has no documents; run scripts/ingest_docs.py")
        embedder = embedder or default_embedder()
        mismatch = _model_mismatch(col, embedder)
        if mismatch:
            return error(mismatch)
    except Exception as exc:
        logger.exception("collection check failed")
        return error(f"chroma_error: {type(exc).__name__}: {exc}")

    try:
        qvec = embedder([query.strip()])[0]
    except Exception as exc:
        logger.exception("query embedding failed")
        return error(f"embedding_error: {type(exc).__name__}: {exc}")
    try:
        res = col.query(query_embeddings=[qvec], n_results=min(top_k, n_chunks),
                        include=["documents", "metadatas", "distances"])
    except Exception as exc:
        logger.exception("chroma query failed")
        return error(f"chroma_error: {type(exc).__name__}: {exc}")

    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        meta = dict(meta or {})
        results.append({
            "text": doc, "source": meta.get("source"), "page": meta.get("page"),
            "title": meta.get("title"), "doc_id": meta.get("doc_id"), "chunk_id": meta.get("chunk_id"),
            "chunk_index": meta.get("chunk_index"), "distance": round(float(dist), 4),
            "similarity": round(1.0 - float(dist), 4), "metadata": meta})
    logger.info("search %r top_k=%d -> %d results (best similarity %s)", query.strip()[:80], top_k,
                len(results), results[0]["similarity"] if results else None)
    return ok({"query": query.strip(), "top_k": top_k, "collection": name,
               "embedding_model": embedder.model_name, "score_note": SIMILARITY_NOTE, "results": results})


# ----------------------------------------------------------------------------- statistics
def get_collection_stats(
    collection_name: str | None = None,
    chroma_path: Path | str | None = None,
) -> ToolResult:
    name = collection_name or config.CHROMA_COLLECTION
    col, err = _open_collection(name, chroma_path)
    if err:
        return err
    try:
        got = col.get(include=["metadatas"])
    except Exception as exc:
        return error(f"chroma_error: {type(exc).__name__}: {exc}")
    docs: dict[str, dict[str, Any]] = {}
    for m in got["metadatas"]:
        d = docs.setdefault(m["doc_id"], {"source": m.get("source"), "doc_id": m["doc_id"], "title": m.get("title"),
                                          "file_type": m.get("file_type"), "n_chunks": 0})
        d["n_chunks"] += 1
    return ok({"collection": name, "chroma_path": str(Path(chroma_path or config.CHROMA_PATH)),
               "embedding_model": (col.metadata or {}).get("embedding_model"),
               "n_chunks": len(got["ids"]), "n_documents": len(docs),
               "documents": sorted(docs.values(), key=lambda d: str(d["source"]))})
