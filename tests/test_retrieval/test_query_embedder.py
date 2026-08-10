from __future__ import annotations

import pytest

from src.search.query_embedder import QueryEmbedder
from tests.test_retrieval.conftest import FakeEmbedder


def test_embed_query_delegates_to_embed_texts_as_single_item_batch():
    fake = FakeEmbedder(vector=[0.5, 0.6, 0.7])
    qe = QueryEmbedder(fake)  # type: ignore[arg-type]

    vector = qe.embed_query("What is the travel reimbursement limit?")

    assert vector == [0.5, 0.6, 0.7]
    # Confirms reuse of the batch-shaped Embedder API as a batch-of-one,
    # not a separate/duplicated embedding code path.
    assert fake.calls == [["What is the travel reimbursement limit?"]]


def test_embed_query_rejects_empty_string():
    qe = QueryEmbedder(FakeEmbedder())  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        qe.embed_query("")


def test_embed_query_rejects_whitespace_only_string():
    qe = QueryEmbedder(FakeEmbedder())  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        qe.embed_query("   \n\t  ")


def test_embed_query_propagates_embedder_failures():
    fake = FakeEmbedder(error=RuntimeError("Failed to embed batch after 5 attempts"))
    qe = QueryEmbedder(fake)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="Failed to embed batch"):
        qe.embed_query("some query")
