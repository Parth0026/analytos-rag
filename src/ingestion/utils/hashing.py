"""Stable ID generation for documents and chunks.

IDs must be deterministic across re-runs of the pipeline (so re-ingesting an
unchanged file produces the same document_id/chunk_id, which matters for
idempotent upserts into Azure AI Search later).
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def hash_file_contents(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """
    Compute a SHA-256 hash of a file's contents, streamed to stay memory-safe
    for large workbooks/PDFs.

    Args:
        path: Path to the file.
        chunk_size: Bytes read per iteration.

    Returns:
        Hex digest string.
    """
    sha256 = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            sha256.update(block)
    return sha256.hexdigest()


def make_document_id(path: Path, file_hash: str) -> str:
    """
    Build a stable document_id from the file's relative path and content hash.

    Using both means: the same content re-ingested from the same path yields
    the same ID (idempotent), while a genuinely new/renamed file gets a new ID.
    """
    basis = f"{path.as_posix()}::{file_hash[:16]}"
    return "doc_" + hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]


def make_chunk_id(document_id: str, chunk_index: int, content: str) -> str:
    """Build a stable chunk_id from its document, position, and content."""
    basis = f"{document_id}::{chunk_index}::{content}"
    return "chunk_" + hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]
