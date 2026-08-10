#!/usr/bin/env python3
"""
CLI entry point for the document ingestion layer.

This only runs parsing -> normalization -> chunking. It does NOT call any
embedding model and does NOT touch Azure AI Search - by design, per the
current stage of the project.

Usage:
    python scripts/run_ingestion.py --input data/ --output data/processed/chunks.jsonl
    python scripts/run_ingestion.py --input data/ --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as `python scripts/run_ingestion.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.config import IngestionConfig
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.utils.logging_config import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Analytos ingestion pipeline.")
    parser.add_argument(
        "--input", default="data", help="Root directory to recursively ingest (default: data/)"
    )
    parser.add_argument(
        "--output",
        default="data/processed/chunks.jsonl",
        help="Where to write chunks as JSONL (default: data/processed/chunks.jsonl)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and chunk but do not write output to disk; just print a summary.",
    )
    parser.add_argument(
        "--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = IngestionConfig(log_level=args.log_level)
    pipeline = IngestionPipeline(config)

    result = pipeline.run(args.input)

    print("\n" + "=" * 60)
    print(result.summary())
    print("=" * 60)

    if result.failed_documents:
        print("\nFailed / partially-failed documents:")
        for path, reason in result.failed_documents:
            print(f"  - {path}: {reason}")

    if args.dry_run:
        logger.info("Dry run - not writing output.")
        return 0

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        for chunk in result.chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    logger.info("Wrote %d chunks to %s", len(result.chunks), output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
