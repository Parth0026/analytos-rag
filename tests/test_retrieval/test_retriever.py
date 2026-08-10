from __future__ import annotations

import pytest
from azure.core.exceptions import HttpResponseError
from azure.search.documents.models import VectorizedQuery

from src.search.retriever import RetrievalError, Retriever, build_odata_filter
from tests.test_retrieval.conftest import make_hit


# ---------------------------------------------------------------------------
# build_odata_filter
# ---------------------------------------------------------------------------


def test_build_odata_filter_returns_none_when_no_filters_given():
    assert build_odata_filter() is None


def test_build_odata_filter_single_string_field():
    assert build_odata_filter(department="Finance") == "department eq 'Finance'"


def test_build_odata_filter_boolean_rendered_unquoted_lowercase():
    assert build_odata_filter(is_current=True) == "is_current eq true"
    assert build_odata_filter(is_current=False) == "is_current eq false"


def test_build_odata_filter_escapes_embedded_single_quote():
    result = build_odata_filter(department="Finance's Team")
    assert result == "department eq 'Finance''s Team'"


def test_build_odata_filter_multiple_fields_are_and_joined():
    result = build_odata_filter(department="Finance", is_current=True, version="v2")
    assert result == "department eq 'Finance' and is_current eq true and version eq 'v2'"


def test_build_odata_filter_omits_none_fields():
    result = build_odata_filter(department="Finance", version=None, is_current=None)
    assert result == "department eq 'Finance'"


def test_build_odata_filter_all_five_allowed_fields():
    result = build_odata_filter(
        department="Finance",
        document_type="pdf",
        is_current=True,
        version="v2",
        content_type="text",
    )
    assert result == (
        "department eq 'Finance' and document_type eq 'pdf' and is_current eq true "
        "and version eq 'v2' and content_type eq 'text'"
    )


def test_build_odata_filter_rejects_unsupported_value_type():
    with pytest.raises(TypeError):
        build_odata_filter(department=123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Retriever.search - request construction
# ---------------------------------------------------------------------------


def test_search_calls_azure_with_search_text_and_vector_query(mock_search_client, query_embedder):
    mock_search_client.search.return_value = [make_hit()]
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("What is the travel reimbursement limit?", top_k=5)

    assert mock_search_client.search.call_count == 1
    _, kwargs = mock_search_client.search.call_args

    assert kwargs["search_text"] == "What is the travel reimbursement limit?"
    assert kwargs["search_fields"] == ["content"]
    assert kwargs["top"] == 5

    vector_queries = kwargs["vector_queries"]
    assert len(vector_queries) == 1
    vq = vector_queries[0]
    assert isinstance(vq, VectorizedQuery)
    assert vq.vector == [0.1, 0.2, 0.3]  # from FakeEmbedder's default vector
    assert vq.k_nearest_neighbors == 5
    assert vq.fields == "content_vector"


def test_search_uses_query_embedder_for_the_vector(mock_search_client, fake_embedder, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("some query", top_k=3)

    # The exact same text reached the embedder as a single-item batch.
    assert fake_embedder.calls == [["some query"]]


def test_search_top_k_propagates_to_k_nearest_neighbors_and_top(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=10)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["top"] == 10
    assert kwargs["vector_queries"][0].k_nearest_neighbors == 10


def test_search_does_not_expose_client_side_score_fusion(mock_search_client, query_embedder):
    """No manual fusion parameters are ever passed - RRF is left entirely
    to the Azure service by supplying both search_text and vector_queries
    in a single call."""
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5)

    _, kwargs = mock_search_client.search.call_args
    assert "scoring_profile" not in kwargs or kwargs.get("scoring_profile") is None
    # search_text and vector_queries both present in the SAME call:
    assert kwargs["search_text"] is not None
    assert kwargs["vector_queries"] is not None


def test_search_passes_filter_through_to_azure(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, department="Finance", is_current=True)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["filter"] == "department eq 'Finance' and is_current eq true"


def test_search_filter_is_none_when_no_filters_supplied(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["filter"] is None


def test_search_select_excludes_content_vector(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5)

    _, kwargs = mock_search_client.search.call_args
    assert "content_vector" not in kwargs["select"]
    assert "content" in kwargs["select"]
    assert "chunk_id" in kwargs["select"]


# ---------------------------------------------------------------------------
# Retriever.search - result mapping
# ---------------------------------------------------------------------------


def test_search_maps_hits_to_retrieved_chunks_preserving_citation_fields(
    mock_search_client, query_embedder
):
    mock_search_client.search.return_value = [
        make_hit(chunk_id="c1", score=2.0, section="Travel Expenses", page_number=3),
    ]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5)

    assert len(result.results) == 1
    chunk = result.results[0]
    assert chunk.chunk_id == "c1"
    assert chunk.document_name == "ExpensePolicy.pdf"
    assert chunk.section == "Travel Expenses"
    assert chunk.page_number == 3
    assert chunk.score == 2.0
    assert chunk.rank == 1


def test_search_assigns_rank_by_result_position(mock_search_client, query_embedder):
    mock_search_client.search.return_value = [
        make_hit(chunk_id="c1", score=3.0),
        make_hit(chunk_id="c2", score=2.0),
        make_hit(chunk_id="c3", score=1.0),
    ]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5)

    ranks = [c.rank for c in result.results]
    ids = [c.chunk_id for c in result.results]
    assert ranks == [1, 2, 3]
    assert ids == ["c1", "c2", "c3"]


def test_search_never_invents_a_score_field(mock_search_client, query_embedder):
    """Score must come directly from @search.score, never be computed."""
    mock_search_client.search.return_value = [make_hit(score=0.987)]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5)

    assert result.results[0].score == 0.987


def test_search_handles_missing_optional_metadata_gracefully(mock_search_client, query_embedder):
    """E.g. an Excel-derived chunk with sheet_name but no page_number, or
    vice versa for a PDF chunk - missing fields map to None, no crash."""
    sparse_hit = {
        "chunk_id": "c1",
        "content": "some content",
        "@search.score": 1.0,
        # everything else absent
    }
    mock_search_client.search.return_value = [sparse_hit]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5)

    chunk = result.results[0]
    assert chunk.chunk_id == "c1"
    assert chunk.content == "some content"
    assert chunk.document_name is None
    assert chunk.page_number is None
    assert chunk.sheet_name is None


# ---------------------------------------------------------------------------
# Retriever.search - error handling / edge cases
# ---------------------------------------------------------------------------


def test_search_rejects_empty_query(mock_search_client, query_embedder):
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(ValueError):
        retriever.search("", top_k=5)

    mock_search_client.search.assert_not_called()


def test_search_rejects_whitespace_only_query(mock_search_client, query_embedder):
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(ValueError):
        retriever.search("   ", top_k=5)


def test_search_rejects_invalid_top_k(mock_search_client, query_embedder):
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(ValueError):
        retriever.search("q", top_k=0)


def test_search_returns_empty_result_when_azure_returns_no_hits(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5)

    assert result.results == []
    assert result.query == "q"


def test_search_wraps_azure_http_error(mock_search_client, query_embedder):
    mock_search_client.search.side_effect = HttpResponseError("service unavailable")
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(RetrievalError, match="Azure AI Search request failed"):
        retriever.search("q", top_k=5)


def test_search_wraps_embedding_failure(mock_search_client):
    from src.search.query_embedder import QueryEmbedder
    from tests.test_retrieval.conftest import FakeEmbedder

    failing_embedder = QueryEmbedder(FakeEmbedder(error=RuntimeError("embedding service down")))  # type: ignore[arg-type]
    retriever = Retriever(mock_search_client, failing_embedder)

    with pytest.raises(RetrievalError, match="Query embedding failed"):
        retriever.search("q", top_k=5)

    mock_search_client.search.assert_not_called()


def test_search_propagates_empty_query_before_touching_embedder_or_azure(
    mock_search_client, fake_embedder, query_embedder
):
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(ValueError):
        retriever.search("", top_k=5)

    assert fake_embedder.calls == []
    mock_search_client.search.assert_not_called()


# ---------------------------------------------------------------------------
# Retriever.search - Stage 4: semantic reranking (rerank / candidate_k)
# ---------------------------------------------------------------------------


from src.search.retriever import _DEFAULT_CANDIDATE_K
from src.search.index_schema import SEMANTIC_CONFIG_NAME


def test_search_rerank_false_sends_no_semantic_kwargs(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=False)

    _, kwargs = mock_search_client.search.call_args
    assert "query_type" not in kwargs
    assert "semantic_configuration_name" not in kwargs


def test_search_rerank_defaults_to_false(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5)

    _, kwargs = mock_search_client.search.call_args
    assert "query_type" not in kwargs
    assert "semantic_configuration_name" not in kwargs


def test_search_rerank_false_keeps_k_nearest_neighbors_equal_to_top_k(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=7, rerank=False)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["vector_queries"][0].k_nearest_neighbors == 7


def test_search_rerank_true_sends_query_type_semantic(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=True, candidate_k=50)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["query_type"] == "semantic"


def test_search_rerank_true_sends_configured_semantic_configuration_name(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=True, candidate_k=50)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["semantic_configuration_name"] == SEMANTIC_CONFIG_NAME


def test_search_rerank_true_uses_custom_semantic_configuration_name(mock_search_client, query_embedder):
    retriever = Retriever(mock_search_client, query_embedder, semantic_config_name="custom-semantic-config")
    mock_search_client.search.return_value = []

    retriever.search("q", top_k=5, rerank=True, candidate_k=50)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["semantic_configuration_name"] == "custom-semantic-config"


def test_search_candidate_k_controls_k_nearest_neighbors_when_reranking(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=True, candidate_k=50)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["vector_queries"][0].k_nearest_neighbors == 50


def test_search_top_k_still_controls_final_top_when_reranking(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=True, candidate_k=50)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["top"] == 5


def test_search_default_candidate_k_is_50_when_reranking(mock_search_client, query_embedder):
    assert _DEFAULT_CANDIDATE_K == 50

    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=True)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["vector_queries"][0].k_nearest_neighbors == 50


def test_search_rejects_candidate_k_below_top_k_when_reranking(mock_search_client, query_embedder):
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(ValueError):
        retriever.search("q", top_k=10, rerank=True, candidate_k=5)

    mock_search_client.search.assert_not_called()


def test_search_candidate_k_below_top_k_is_allowed_when_not_reranking(mock_search_client, query_embedder):
    # candidate_k is only meaningful (and only validated) when rerank=True.
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=10, rerank=False, candidate_k=5)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["vector_queries"][0].k_nearest_neighbors == 10


# ---------------------------------------------------------------------------
# Retriever.search - Stage 4: reranker_score result mapping
# ---------------------------------------------------------------------------


def test_search_maps_reranker_score_when_present(mock_search_client, query_embedder):
    mock_search_client.search.return_value = [
        {
            "chunk_id": "c1",
            "content": "some content",
            "@search.score": 1.23,
            "@search.rerankerScore": 2.87,
        }
    ]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5, rerank=True)

    assert result.results[0].reranker_score == 2.87


def test_search_reranker_score_is_none_when_missing(mock_search_client, query_embedder):
    mock_search_client.search.return_value = [make_hit(chunk_id="c1", score=1.23)]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5, rerank=False)

    assert result.results[0].reranker_score is None


def test_search_score_mapping_unchanged_when_reranker_score_also_present(mock_search_client, query_embedder):
    mock_search_client.search.return_value = [
        {
            "chunk_id": "c1",
            "content": "some content",
            "@search.score": 1.23,
            "@search.rerankerScore": 2.87,
        }
    ]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5, rerank=True)

    assert result.results[0].score == 1.23


def test_search_ranks_assigned_in_order_when_reranking(mock_search_client, query_embedder):
    mock_search_client.search.return_value = [
        {"chunk_id": "c1", "content": "first", "@search.score": 2.0, "@search.rerankerScore": 3.0},
        {"chunk_id": "c2", "content": "second", "@search.score": 1.0, "@search.rerankerScore": 2.5},
    ]
    retriever = Retriever(mock_search_client, query_embedder)

    result = retriever.search("q", top_k=5, rerank=True)

    ranks = [c.rank for c in result.results]
    ids = [c.chunk_id for c in result.results]
    assert ranks == [1, 2]
    assert ids == ["c1", "c2"]


# ---------------------------------------------------------------------------
# Retriever.search - Stage 4: existing behavior preserved when reranking
# ---------------------------------------------------------------------------


def test_search_filter_still_applied_when_reranking(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=True, department="Finance", is_current=True)

    _, kwargs = mock_search_client.search.call_args
    assert kwargs["filter"] == "department eq 'Finance' and is_current eq true"


def test_search_select_fields_unchanged_when_reranking(mock_search_client, query_embedder):
    mock_search_client.search.return_value = []
    retriever = Retriever(mock_search_client, query_embedder)

    retriever.search("q", top_k=5, rerank=True)

    _, kwargs = mock_search_client.search.call_args
    assert "content_vector" not in kwargs["select"]
    assert "content" in kwargs["select"]
    assert "chunk_id" in kwargs["select"]


def test_search_wraps_azure_http_error_when_reranking(mock_search_client, query_embedder):
    mock_search_client.search.side_effect = HttpResponseError("service unavailable")
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(RetrievalError, match="Azure AI Search request failed"):
        retriever.search("q", top_k=5, rerank=True)


def test_search_rejects_empty_query_when_reranking(mock_search_client, query_embedder):
    retriever = Retriever(mock_search_client, query_embedder)

    with pytest.raises(ValueError):
        retriever.search("", top_k=5, rerank=True)

    mock_search_client.search.assert_not_called()
