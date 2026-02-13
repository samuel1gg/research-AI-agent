#!/usr/bin/env python3
"""CLI to ingest documents into ChromaDB. Usage: python scripts/ingest.py <data_dir> [--collection documents]."""
import argparse
import sys
from pathlib import Path

# Ensure app is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings
from app.rag.ingest import ingest_documents


def main():
    parser = argparse.ArgumentParser(description="Ingest documents for RAG (pdfs/, txt/, md/ under data_dir)")
    parser.add_argument("data_dir", type=str, help="Directory containing pdfs/, txt/, and/or md/")
    parser.add_argument("--collection", type=str, default="documents", help="ChromaDB collection name")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"Error: not a directory: {data_dir}", file=sys.stderr)
        sys.exit(1)
    settings = get_settings()
    n = ingest_documents(data_dir, collection_name=args.collection, settings=settings)
    print(f"Ingested {n} chunks into collection '{args.collection}'.")


if __name__ == "__main__":
    main()
