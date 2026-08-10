"""Shared fixtures for tests/test_retrieval.

Everything here is a fake/mock - no real Azure OpenAI or Azure Search
network calls are made anywhere in this test package.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.search.query_embedder import QueryEmbedder


class FakeEmbedder:
    """Stands in for src.embeddings.embedder.Embedder.

    Records calls so tests can assert exactly how it was invoked, and
    returns a deterministic fixed-length vector so tests don't depend on
    real embedding values.
    """

    def __init__(self, vector: list[float] | None = None, error: Exception | None = None):
        self.calls: list[list[str]] = []
        self._vector = vector if vector is not None else [0.1, 0.2, 0.3]
        self._error = error

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if self._error is not None:
            raise self._error
        return [self._vector for _ in texts]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def query_embedder(fake_embedder: FakeEmbedder) -> QueryEmbedder:
    return QueryEmbedder(fake_embedder)  # type: ignore[arg-type]


@pytest.fixture
def mock_search_client() -> MagicMock:
    """A MagicMock standing in for azure.search.documents.SearchClient.

    Tests configure `.search.return_value` (an iterable of dicts) per case.
    """
    return MagicMock()


def make_hit(
    chunk_id: str = "chunk-1",
    content: str = "Some chunk content.",
    score: float = 1.23,
    **overrides,
) -> dict:
    """Build a raw Azure Search hit dict (what SearchClient.search yields)."""
    hit = {
        "chunk_id": chunk_id,
        "document_id": "doc-1",
        "content": content,
        "document_name": "ExpensePolicy.pdf",
        "document_type": "pdf",
        "department": "Finance",
        "source": "data/ExpensePolicy.pdf",
        "section": "Travel Expenses",
        "page_number": 3,
        "sheet_name": None,
        "version": "v2",
        "effective_date": "2025-01-01T00:00:00+00:00",
        "is_current": True,
        "content_type": "text",
        "chunk_index": 4,
        "@search.score": score,
    }
    hit.update(overrides)
    return hit
