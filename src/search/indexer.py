"""
Idempotent index creation and document upload.

Index creation: ``create_or_update_index`` upserts the schema - safe to call
every run.

Document upload: ``merge_or_upload_documents`` upserts per ``chunk_id`` (the
index key) - re-indexing the same chunks.jsonl updates existing documents in
place rather than duplicating them. Failed documents within a batch (as
reported per-item by the Search service) are retried independently of the
rest of the batch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from azure.search.documents import SearchClient

from src.config import Settings
from src.ingestion.utils.logging_config import get_logger
from src.search.index_schema import build_index
from src.search.search_client import get_index_client

logger = get_logger(__name__)


@dataclass
class UploadResult:
    """Outcome of an upload run."""

    uploaded: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (chunk_id, error_message)


def ensure_index(settings: Settings) -> None:
    """Create the index if absent, or update its schema in place if present."""
    client = get_index_client(settings)
    index = build_index(settings.search_index_name, settings.embedding_dimensions)
    client.create_or_update_index(index)
    logger.info(
        "Index '%s' created/updated (vector dimensions=%d).",
        settings.search_index_name,
        settings.embedding_dimensions,
    )


def _to_datetimeoffset(value: Any) -> str | None:
    """Convert a ``YYYY-MM-DD`` effective_date string to full ISO 8601 with UTC offset."""
    if not value:
        return None
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return parsed.isoformat()
    except ValueError:
        return None


def build_search_document(chunk: dict[str, Any], vector: list[float]) -> dict[str, Any]:
    """Flatten one ingestion chunk record (plus its embedding vector) into an index document."""
    metadata = chunk.get("metadata") or {}
    return {
        "chunk_id": chunk["chunk_id"],
        "document_id": chunk["document_id"],
        "content": chunk["content"],
        "content_vector": vector,
        "document_name": metadata.get("document_name"),
        "document_type": metadata.get("document_type"),
        "department": metadata.get("department"),
        "source": metadata.get("source"),
        "section": metadata.get("section"),
        "page_number": metadata.get("page_number"),
        "sheet_name": metadata.get("sheet_name"),
        "version": metadata.get("version"),
        "effective_date": _to_datetimeoffset(metadata.get("effective_date")),
        "is_current": metadata.get("is_current"),
        "content_type": chunk.get("content_type"),
        "chunk_index": chunk.get("chunk_index"),
    }


def upload_chunks(
    client: SearchClient,
    chunks: list[dict[str, Any]],
    vectors: list[list[float]],
    settings: Settings,
) -> UploadResult:
    """
    Build search documents from chunks + vectors and upload them in batches.

    Args:
        client: A ``SearchClient`` bound to the target index.
        chunks: Raw chunk records (from chunk_loader.load_chunks).
        vectors: Embedding vectors, same order/length as ``chunks``.
        settings: Batch size / retry configuration.

    Returns:
        ``UploadResult`` with the total uploaded count and any failures.
    """
    documents = [build_search_document(c, v) for c, v in zip(chunks, vectors)]

    result = UploadResult()
    batch_size = settings.upload_batch_size

    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        pending = {doc["chunk_id"]: doc for doc in batch}

        for attempt in range(1, settings.max_retries + 1):
            if not pending:
                break
            response = client.merge_or_upload_documents(documents=list(pending.values()))

            still_failing: dict[str, dict[str, Any]] = {}
            for item in response:
                if item.succeeded:
                    result.uploaded += 1
                    pending.pop(item.key, None)
                else:
                    still_failing[item.key] = pending[item.key]

            pending = still_failing
            if pending and attempt < settings.max_retries:
                wait = settings.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "%d document(s) failed to upload (attempt %d/%d). Retrying in %.1fs.",
                    len(pending),
                    attempt,
                    settings.max_retries,
                    wait,
                )
                time.sleep(wait)

        for chunk_id in pending:
            logger.error(
                "Giving up on chunk_id=%s after %d attempts.", chunk_id, settings.max_retries
            )
            result.failed.append((chunk_id, "upload failed after max retries"))

    logger.info("Upload complete: %d succeeded, %d failed.", result.uploaded, len(result.failed))
    return result
