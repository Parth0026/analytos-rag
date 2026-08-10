#!/usr/bin/env python3
"""
CLI entry point for Stage 2: embeddings + Azure AI Search indexing.

Reads Stage 1's chunks.jsonl, generates embeddings via Azure OpenAI, ensures
the Azure AI Search index schema exists, and upserts chunks + vectors +
metadata in batches. Idempotent: re-running is always safe because each
chunk's deterministic ``chunk_id`` is the index key, so re-indexing merges
in place rather than duplicating documents.

Usage:
    python scripts/build_search_index.py
    python scripts/build_search_index.py --chunks data/processed/chunks.jsonl
    python scripts/build_search_index.py --index-name analytos-chunks-dev
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/build_search_index.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunk_loader import load_chunks
from src.config import MissingConfigError, Settings
from src.embeddings.embedder import Embedder
from src.ingestion.utils.logging_config import get_logger
from src.search.indexer import ensure_index, upload_chunks
from src.search.search_client import get_search_client

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed chunks.jsonl and index into Azure AI Search."
    )
    parser.add_argument(
        "--chunks",
        default="data/processed/chunks.jsonl",
        help="Path to chunks.jsonl produced by scripts/run_ingestion.py",
    )
    parser.add_argument(
        "--index-name",
        default=None,
        help="Override the Azure AI Search index name (default: from "
        "AZURE_SEARCH_INDEX_NAME env var, or 'analytos-chunks').",
    )
    parser.add_argument(
        "--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        settings = Settings.from_env()
    except MissingConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.index_name:
        settings.search_index_name = args.index_name

    try:
        chunks = load_chunks(args.chunks)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not chunks:
        print("No chunks to index.")
        return 0

    print(f"Ensuring index '{settings.search_index_name}' exists...")
    try:
        ensure_index(settings)
    except Exception as exc:  # noqa: BLE001
        print(f"Index creation/update failed: {exc}", file=sys.stderr)
        return 1

    print(f"Embedding {len(chunks)} chunk(s) via '{settings.embedding_deployment}'...")
    try:
        vectors = Embedder(settings).embed_texts([c["content"] for c in chunks])
    except RuntimeError as exc:
        print(f"Embedding generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Uploading {len(chunks)} document(s) to Azure AI Search...")
    search_client = get_search_client(settings)
    result = upload_chunks(search_client, chunks, vectors, settings)

    print("\n" + "=" * 60)
    print(f"Chunks loaded:        {len(chunks)}")
    print(f"Embeddings generated: {len(vectors)}")
    print(f"Documents uploaded:   {result.uploaded}")
    print(f"Documents failed:     {len(result.failed)}")
    print("=" * 60)

    if result.failed:
        print("\nFailed documents:")
        for chunk_id, reason in result.failed:
            print(f"  - {chunk_id}: {reason}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
