from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.config import Settings
from src.search.indexer import build_search_document, ensure_index, upload_chunks


def _result_item(key: str, succeeded: bool) -> SimpleNamespace:
    return SimpleNamespace(key=key, succeeded=succeeded)


def test_build_search_document_flattens_metadata_and_converts_date():
    chunk = {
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
    }
    doc = build_search_document(chunk, [0.1, 0.2, 0.3])

    assert doc["chunk_id"] == "doc1-chunk0"
    assert doc["content_vector"] == [0.1, 0.2, 0.3]
    assert doc["department"] == "HR"
    assert doc["version"] == "2"
    assert doc["effective_date"] == "2024-06-01T00:00:00+00:00"
    assert doc["is_current"] is True


def test_build_search_document_handles_missing_effective_date():
    chunk = {
        "chunk_id": "doc2-chunk0",
        "document_id": "doc2",
        "content": "Starter tier is $29.",
        "content_type": "table",
        "chunk_index": 0,
        "metadata": {"effective_date": None, "is_current": None},
    }
    doc = build_search_document(chunk, [0.1])
    assert doc["effective_date"] is None
    assert doc["is_current"] is None


@patch("src.search.indexer.get_index_client")
def test_ensure_index_calls_create_or_update(mock_get_client, dummy_settings: Settings):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    ensure_index(dummy_settings)

    mock_client.create_or_update_index.assert_called_once()
    submitted_index = mock_client.create_or_update_index.call_args[0][0]
    assert submitted_index.name == dummy_settings.search_index_name


def test_upload_chunks_uploads_all_documents_when_all_succeed(dummy_settings: Settings):
    mock_client = MagicMock()
    chunks = [
        {"chunk_id": f"c{i}", "document_id": "d1", "content": f"text {i}", "metadata": {}}
        for i in range(3)
    ]
    vectors = [[0.1] * 3 for _ in chunks]
    # upload_batch_size=2 -> batches of [c0,c1] and [c2]
    mock_client.merge_or_upload_documents.side_effect = [
        [_result_item("c0", True), _result_item("c1", True)],
        [_result_item("c2", True)],
    ]

    result = upload_chunks(mock_client, chunks, vectors, dummy_settings)

    assert result.uploaded == 3
    assert result.failed == []
    assert mock_client.merge_or_upload_documents.call_count == 2


def test_upload_chunks_retries_only_failed_documents(dummy_settings: Settings):
    mock_client = MagicMock()
    chunks = [{"chunk_id": "c0", "document_id": "d1", "content": "text", "metadata": {}}]
    vectors = [[0.1] * 3]
    mock_client.merge_or_upload_documents.side_effect = [
        [_result_item("c0", False)],
        [_result_item("c0", True)],
    ]

    result = upload_chunks(mock_client, chunks, vectors, dummy_settings)

    assert result.uploaded == 1
    assert result.failed == []
    assert mock_client.merge_or_upload_documents.call_count == 2


def test_upload_chunks_reports_failures_after_max_retries(dummy_settings: Settings):
    mock_client = MagicMock()
    chunks = [{"chunk_id": "c0", "document_id": "d1", "content": "text", "metadata": {}}]
    vectors = [[0.1] * 3]
    mock_client.merge_or_upload_documents.return_value = [_result_item("c0", False)]

    result = upload_chunks(mock_client, chunks, vectors, dummy_settings)

    assert result.uploaded == 0
    assert result.failed == [("c0", "upload failed after max retries")]
    assert mock_client.merge_or_upload_documents.call_count == dummy_settings.max_retries


def test_upload_chunks_is_idempotent_via_merge_or_upload(dummy_settings: Settings):
    """merge_or_upload_documents (not upload_documents) is the whole idempotency
    guarantee: re-indexing the same chunk_id must upsert, not duplicate."""
    mock_client = MagicMock()
    chunks = [{"chunk_id": "c0", "document_id": "d1", "content": "text", "metadata": {}}]
    vectors = [[0.1] * 3]
    mock_client.merge_or_upload_documents.return_value = [_result_item("c0", True)]

    upload_chunks(mock_client, chunks, vectors, dummy_settings)
    upload_chunks(mock_client, chunks, vectors, dummy_settings)

    assert not mock_client.upload_documents.called
    assert mock_client.merge_or_upload_documents.call_count == 2
