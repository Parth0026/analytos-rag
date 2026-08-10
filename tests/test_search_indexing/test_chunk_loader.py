from __future__ import annotations

from pathlib import Path

import pytest

from src.chunk_loader import load_chunks


def test_load_chunks_reads_valid_records(sample_chunks_path: Path):
    chunks = load_chunks(sample_chunks_path)
    assert len(chunks) == 3
    assert {c["chunk_id"] for c in chunks} == {"doc1-chunk0", "doc1-chunk1", "doc2-chunk0"}


def test_load_chunks_skips_malformed_and_incomplete_lines(sample_chunks_path: Path):
    chunks = load_chunks(sample_chunks_path)
    # "not valid json" and the missing-chunk_id record must both be skipped.
    assert all("chunk_id" in c and "document_id" in c and "content" in c for c in chunks)


def test_load_chunks_raises_on_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "does_not_exist.jsonl")
