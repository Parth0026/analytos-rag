"""Azure AI Search index schema for Analytos chunks.

Field attributes (searchable / filterable / facetable / sortable) are
driven directly by the RAG requirements this index must support: hybrid
(keyword + vector) retrieval, Stage 4 semantic reranking,
department/version/currentness filtering, and page/sheet citations.
"""

from __future__ import annotations

from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchAlgorithmMetric,
    VectorSearchProfile,
)

_VECTOR_ALGORITHM_NAME = "chunks-hnsw"
_VECTOR_PROFILE_NAME = "chunks-vector-profile"

# Stage 4: semantic ranker configuration name. Kept as a module constant
# (mirrored in Settings.semantic_config_name) so index creation and query
# time always agree on the name without either side hardcoding a literal
# independently.
SEMANTIC_CONFIG_NAME = "analytos-semantic-config"


def build_index(index_name: str, embedding_dimensions: int) -> SearchIndex:
    """Construct the SearchIndex definition for Analytos chunks."""
    fields = [
        SimpleField(name="chunk_id", type=SearchFieldDataType.String, key=True),
        SimpleField(
            name="document_id",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=embedding_dimensions,
            vector_search_profile_name=_VECTOR_PROFILE_NAME,
        ),
        SearchableField(
            name="document_name",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),
        SimpleField(
            name="document_type",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),
        SimpleField(
            name="department", type=SearchFieldDataType.String, filterable=True, facetable=True
        ),
        SimpleField(name="source", type=SearchFieldDataType.String),
        SearchableField(name="section", type=SearchFieldDataType.String, filterable=True),
        SimpleField(
            name="page_number", type=SearchFieldDataType.Int32, filterable=True, sortable=True
        ),
        SimpleField(
            name="sheet_name", type=SearchFieldDataType.String, filterable=True, facetable=True
        ),
        SimpleField(
            name="version", type=SearchFieldDataType.String, filterable=True, facetable=True
        ),
        SimpleField(
            name="effective_date",
            type=SearchFieldDataType.DateTimeOffset,
            filterable=True,
            sortable=True,
        ),
        SimpleField(
            name="is_current", type=SearchFieldDataType.Boolean, filterable=True, facetable=True
        ),
        SimpleField(
            name="content_type", type=SearchFieldDataType.String, filterable=True, facetable=True
        ),
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32, sortable=True),
    ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name=_VECTOR_ALGORITHM_NAME,
                parameters=HnswParameters(
                    metric=VectorSearchAlgorithmMetric.COSINE,
                    m=4,
                    ef_construction=400,
                    ef_search=500,
                ),
            )
        ],
        profiles=[
            VectorSearchProfile(
                name=_VECTOR_PROFILE_NAME,
                algorithm_configuration_name=_VECTOR_ALGORITHM_NAME,
            )
        ],
    )

    # Stage 4: semantic ranker configuration. This is additive and
    # independent of vector_search above - neither block affects the
    # other, and adding this does not require re-embedding or
    # re-uploading any already-indexed document.
    #
    # No title_field is set: the index has no dedicated natural-language
    # title field (document_name is a filename/identifier, not prose), and
    # Microsoft's guidance is to leave title_field blank rather than
    # mis-assign a non-title field to it.
    semantic_search = SemanticSearch(
        configurations=[
            SemanticConfiguration(
                name=SEMANTIC_CONFIG_NAME,
                prioritized_fields=SemanticPrioritizedFields(
                    content_fields=[SemanticField(field_name="content")],
                    keywords_fields=[SemanticField(field_name="section")],
                ),
            )
        ],
        default_configuration_name=SEMANTIC_CONFIG_NAME,
    )

    return SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic_search,
    )
