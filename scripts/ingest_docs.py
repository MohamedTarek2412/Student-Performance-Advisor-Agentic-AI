"""Ingest documents into ChromaDB: python scripts/ingest_docs.py [PATH] [--reset]

PATH defaults to data/docs (the sample educational documents). Re-running is safe: unchanged
files are skipped and changed files replace only their own chunks.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.tools.rag_tool import get_collection_stats, ingest_documents  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=str(config.DOCS_DIR))
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--chunk-overlap", type=int, default=None)
    ap.add_argument("--reset", action="store_true",
                    help="delete and rebuild ONLY the configured collection first")
    a = ap.parse_args()
    r = ingest_documents(a.path, chunk_size=a.chunk_size, chunk_overlap=a.chunk_overlap, reset=a.reset)
    if r["status"] != "ok":
        print("ERROR:", r["error"])
        sys.exit(1)
    d = r["data"]
    print(f"collection={d['collection']} model={d['embedding_model']} path={d['chroma_path']}")
    for f in d["files"]:
        print(f"  {f['status']:<9} {f['source']:<45} chunks={f.get('n_chunks', '-')}")
    print(f"added {d['n_chunks_added']} chunks; collection now has {d['collection_total_chunks']}")
    print(json.dumps({k: v for k, v in get_collection_stats()["data"].items() if k != "documents"}, indent=1))
