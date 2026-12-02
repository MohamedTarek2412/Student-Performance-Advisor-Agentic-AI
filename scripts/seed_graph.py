"""Seed the sample knowledge graph: python scripts/seed_graph.py [--namespace NS] [--reset]

Idempotent (MERGE only): running it again creates no duplicates. --reset first deletes only
the nodes of the chosen namespace.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.graph_tool import check_connection, initialize_graph  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default=None, help="default: GRAPH_NAMESPACE (edu_sample)")
    ap.add_argument("--reset", action="store_true", help="delete this namespace's nodes before seeding")
    a = ap.parse_args()
    conn = check_connection()
    if conn["status"] != "ok":
        print("ERROR:", conn["error"])
        sys.exit(1)
    print("connected:", conn["data"]["server"], "at", conn["data"]["uri"])
    r = initialize_graph(namespace=a.namespace, reset=a.reset)
    if r["status"] != "ok":
        print("ERROR:", r["error"])
        sys.exit(1)
    d = r["data"]
    print(f"namespace={d['namespace']}  created nodes={d['created_nodes']}  created relationships={d['created_relationships']}")
    print("nodes:", json.dumps(d["counts_after"]["nodes"]))
    print("relationships:", json.dumps(d["counts_after"]["relationships"]))
    print(f"total: {d['counts_after']['total_nodes']} nodes, {d['counts_after']['total_relationships']} relationships")
    print("integrity:", d["integrity"])
