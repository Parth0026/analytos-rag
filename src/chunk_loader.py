"""Loads Stage 1's ``chunks.jsonl`` output for embedding + indexing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.ingestion.utils.logging_config import get_logger

logger = get_logger(__name__)

# Fields every chunk must have to be indexable; anything else is optional
# metadata and defaults to None if absent.
_REQUIRED_FIELDS = ("chunk_id", "document_id", "content")


def load_chunks(path: str | Path) -> list[dict[str, Any]]:
    """
    Read a JSONL file of chunks (as produced by ``scripts/run_ingestion.py``).

    Malformed lines or chunks missing required fields are skipped with a
    warning rather than aborting the whole load - consistent with the
    ingestion layer's "never let one bad item kill the run" behavior.

    Args:
        path: Path to chunks.jsonl.

    Returns:
        List of chunk dicts (raw JSON objects, un-flattened).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    chunks: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON on line %d: %s", line_number, exc)
                continue

            missing = [f for f in _REQUIRED_FIELDS if not record.get(f)]
            if missing:
                logger.warning(
                    "Skipping chunk on line %d - missing required field(s): %s",
                    line_number,
                    missing,
                )
                continue

            chunks.append(record)

    logger.info("Loaded %d chunk(s) from %s", len(chunks), path)
    return chunks
