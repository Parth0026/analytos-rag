"""
tests/test_retrieval/test_index_schema.py

Stage 4 tests for src/search/index_schema.py: verifies the SemanticSearch
configuration added to build_index(), and that the existing vector_search
and fields (Stage 1/2) are unaffected by that addition.
"""
from src.search.index_schema import SEMANTIC_CONFIG_NAME, build_index

_EMBEDDING_DIMENSIONS = 3072
_INDEX_NAME = "analytos-chunks"


def _build():
    return build_index(index_name=_INDEX_NAME, embedding_dimensions=_EMBEDDING_DIMENSIONS)


class TestSemanticSearchConfig:
    def test_semantic_config_name_constant(self):
        assert SEMANTIC_CONFIG_NAME == "analytos-semantic-config"

    def test_semantic_search_present_on_index(self):
        index = _build()
        assert index.semantic_search is not None

    def test_semantic_search_has_one_configuration(self):
        index = _build()
        assert len(index.semantic_search.configurations) == 1

    def test_semantic_configuration_name(self):
        index = _build()
        config = index.semantic_search.configurations[0]
        assert config.name == SEMANTIC_CONFIG_NAME

    def test_content_field_is_content(self):
        index = _build()
        config = index.semantic_search.configurations[0]
        content_fields = config.prioritized_fields.content_fields
        assert len(content_fields) == 1
        assert content_fields[0].field_name == "content"

    def test_keywords_field_is_section(self):
        index = _build()
        config = index.semantic_search.configurations[0]
        keywords_fields = config.prioritized_fields.keywords_fields
        assert len(keywords_fields) == 1
        assert keywords_fields[0].field_name == "section"

    def test_no_title_field_set(self):
        # index has no dedicated prose title field, per the module's docstring
        index = _build()
        config = index.semantic_search.configurations[0]
        assert config.prioritized_fields.title_field is None

    def test_default_configuration_name_matches(self):
        index = _build()
        assert index.semantic_search.default_configuration_name == SEMANTIC_CONFIG_NAME


class TestExistingSchemaUnaffected:
    def test_vector_search_still_present(self):
        index = _build()
        assert index.vector_search is not None

    def test_vector_search_algorithm_unchanged(self):
        index = _build()
        algorithms = index.vector_search.algorithms
        assert len(algorithms) == 1
        assert algorithms[0].name == "chunks-hnsw"

    def test_vector_search_profile_unchanged(self):
        index = _build()
        profiles = index.vector_search.profiles
        assert len(profiles) == 1
        assert profiles[0].name == "chunks-vector-profile"
        assert profiles[0].algorithm_configuration_name == "chunks-hnsw"

    def test_expected_fields_present(self):
        index = _build()
        field_names = {f.name for f in index.fields}
        expected = {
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
            "chunk_index",
        }
        assert expected.issubset(field_names)

    def test_field_count_unchanged_at_sixteen(self):
        index = _build()
        assert len(index.fields) == 16

    def test_key_field_still_chunk_id(self):
        index = _build()
        key_fields = [f for f in index.fields if getattr(f, "key", False)]
        assert len(key_fields) == 1
        assert key_fields[0].name == "chunk_id"

    def test_content_vector_dimensions_use_passed_argument(self):
        index = _build()
        content_vector = next(f for f in index.fields if f.name == "content_vector")
        assert content_vector.vector_search_dimensions == _EMBEDDING_DIMENSIONS

    def test_index_name_uses_passed_argument(self):
        index = _build()
        assert index.name == _INDEX_NAME
