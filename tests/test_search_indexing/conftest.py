from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import Settings


@pytest.fixture
def dummy_settings() -> Settings:
    return Settings(
        search_endpoint="https://example.search.windows.net",
        search_api_key="fake-search-key",
        search_index_name="analytos-chunks-test",
        openai_endpoint="https://example.openai.azure.com",
        openai_api_key="fake-openai-key",
        embedding_deployment="text-embedding-3-large",
        embedding_dimensions=3072,
        embedding_batch_size=2,
        upload_batch_size=2,
        max_retries=3,
        retry_backoff_seconds=0.0,  # no real sleeping in tests
    )


@pytest.fixture
def sample_chunks_path(tmp_path: Path) -> Path:
    chunks = [
        {
            "chunk_id": "doc1-chunk0",
            "document_id": "doc1",
            "content": "Employees get 20 days of annual leave.",
            "content_type": "text",
            "chunk_index": 0,
            "metadata": {
                "document_name": "Leave_Policy.docx",
                "document_type": "docx",
                "department": "HR",
                "source": "HR/Leave_Policy.docx",
                "section": "Leave",
                "page_number": None,
                "sheet_name": None,
                "version": "2",
                "effective_date": "2024-06-01",
                "is_current": True,
            },
        },
        {
            "chunk_id": "doc1-chunk1",
            "document_id": "doc1",
            "content": "Sick leave is capped at 10 days per year.",
            "content_type": "text",
            "chunk_index": 1,
            "metadata": {
                "document_name": "Leave_Policy.docx",
                "document_type": "docx",
                "department": "HR",
                "source": "HR/Leave_Policy.docx",
                "section": "Leave",
                "page_number": None,
                "sheet_name": None,
                "version": "2",
                "effective_date": "2024-06-01",
                "is_current": True,
            },
        },
        {
            "chunk_id": "doc2-chunk0",
            "document_id": "doc2",
            "content": "Starter tier is $29 per seat per month.",
            "content_type": "table",
            "chunk_index": 0,
            "metadata": {
                "document_name": "Pricing_Guide.pdf",
                "document_type": "pdf",
                "department": "Sales",
                "source": "Sales/Pricing_Guide.pdf",
                "section": None,
                "page_number": 1,
                "sheet_name": None,
                "version": None,
                "effective_date": None,
                "is_current": None,
            },
        },
    ]
    path = tmp_path / "chunks.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk) + "\n")
        fh.write("not valid json\n")  # malformed line - should be skipped
        fh.write(json.dumps({"document_id": "doc3", "content": "no chunk_id"}) + "\n")  # missing field
    return path
