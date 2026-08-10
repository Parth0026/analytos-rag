from __future__ import annotations

from src.search.index_schema import build_index


def test_build_index_sets_chunk_id_as_key():
    index = build_index("test-index", 3072)
    key_fields = [f for f in index.fields if f.key]
    assert len(key_fields) == 1
    assert key_fields[0].name == "chunk_id"


def test_build_index_content_vector_has_correct_dimensions_and_profile():
    index = build_index("test-index", 3072)
    vector_field = next(f for f in index.fields if f.name == "content_vector")
    assert vector_field.vector_search_dimensions == 3072
    assert vector_field.vector_search_profile_name == "chunks-vector-profile"


def test_build_index_uses_cosine_hnsw():
    index = build_index("test-index", 3072)
    algorithm = index.vector_search.algorithms[0]
    assert algorithm.kind == "hnsw"
    assert algorithm.parameters.metric == "cosine"


def test_build_index_required_fields_present_and_correctly_attributed():
    index = build_index("test-index", 3072)
    by_name = {f.name: f for f in index.fields}

    required = {
        "chunk_id",
        "document_id",
        "content",
        "content_vector",
        "document_name",
        "document_type",
        "department",
        "source",
        "section",
        "page_number",
        "sheet_name",
        "version",
        "effective_date",
        "is_current",
        "content_type",
    }
    assert required.issubset(by_name.keys())

    # Content must support keyword/BM25 search.
    assert by_name["content"].searchable is True
    # Metadata fields required for filtering must be filterable.
    for name in ("department", "document_type", "version", "is_current", "content_type"):
        assert by_name[name].filterable is True
    # Fields required for citations must be retrievable (not hidden).
    for name in ("document_name", "page_number", "sheet_name", "source"):
        assert by_name[name].hidden in (False, None)


def test_build_index_respects_custom_dimension_count():
    index = build_index("test-index", 1536)
    vector_field = next(f for f in index.fields if f.name == "content_vector")
    assert vector_field.vector_search_dimensions == 1536
