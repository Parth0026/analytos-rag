from __future__ import annotations

from src.search.models import RetrievalResult, RetrievedChunk


def test_retrieved_chunk_requires_only_chunk_id_and_content():
    chunk = RetrievedChunk(chunk_id="c1", content="hello world")

    assert chunk.chunk_id == "c1"
    assert chunk.content == "hello world"
    # Everything else defaults to None - no field is silently required.
    assert chunk.document_id is None
    assert chunk.document_name is None
    assert chunk.section is None
    assert chunk.page_number is None
    assert chunk.sheet_name is None
    assert chunk.is_current is None
    assert chunk.score is None
    assert chunk.rank is None


def test_retrieved_chunk_preserves_all_supplied_fields():
    chunk = RetrievedChunk(
        chunk_id="c1",
        content="hello",
        document_id="d1",
        document_name="Policy.pdf",
        document_type="pdf",
        department="Finance",
        source="data/Policy.pdf",
        section="Travel Expenses",
        page_number=3,
        sheet_name=None,
        version="v2",
        effective_date="2025-01-01T00:00:00+00:00",
        is_current=True,
        content_type="text",
        chunk_index=4,
        score=1.5,
        rank=1,
    )

    assert chunk.document_name == "Policy.pdf"
    assert chunk.section == "Travel Expenses"
    assert chunk.page_number == 3
    assert chunk.is_current is True
    assert chunk.score == 1.5
    assert chunk.rank == 1


def test_retrieval_result_defaults_to_empty_results():
    result = RetrievalResult(query="what is the policy")

    assert result.query == "what is the policy"
    assert result.results == []
    assert result.applied_filter is None
    assert result.top_k == 0


def test_retrieval_result_holds_chunk_list():
    chunk = RetrievedChunk(chunk_id="c1", content="hello")
    result = RetrievalResult(
        query="q", results=[chunk], applied_filter="department eq 'Finance'", top_k=5
    )

    assert result.results == [chunk]
    assert result.applied_filter == "department eq 'Finance'"
    assert result.top_k == 5
