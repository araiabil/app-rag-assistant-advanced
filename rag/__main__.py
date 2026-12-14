"""Query the example retriever without external services."""

import argparse
import json
from pathlib import Path

from rag.retrieval import Retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--mode", choices=("baseline", "enhanced"), default="enhanced")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "data" / "documents.json"
    documents = json.loads(path.read_text(encoding="utf-8"))
    hits = Retriever(documents, args.mode).search(args.query, args.top_k)
    if not hits:
        print("No matching passages found in the knowledge base.")
    for hit in hits:
        print(f"{hit.document_id} ({hit.score:.3f}): {hit.text}")


if __name__ == "__main__":
    main()
