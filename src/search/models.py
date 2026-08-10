"""Public result models for the retrieval layer.

These dataclasses are the only retrieval API surface exposed to callers
(the CLI, and later the answer-generation stage). Raw Azure SDK result
dicts are mapped into these in `retriever.py` and never leaked directly,
so downstream code (and tests) depend on a stable, documented shape
instead of the SDK's response format.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    """One retrieved chunk, with citation metadata preserved.

    Fields mirror the Azure AI Search index schema (see
    src/search/index_schema.py) except for `score` and `rank`, which are
    retrieval-time metadata rather than indexed fields.
    """

    chunk_id: str
    content: str

    # Document / context identifiers.
    document_id: str | None = None
    document_name: str | None = None
    document_type: str | None = None
    department: str | None = None
    source: str | None = None

    # Citation anchors.
    section: str | None = None
    page_number: int | None = None
    sheet_name: str | None = None

    # Versioning.
    version: str | None = None
    effective_date: str | None = None
    is_current: bool | None = None

    # Chunk-level metadata.
    content_type: str | None = None
    chunk_index: int | None = None

    # Retrieval metadata (not stored in the index; produced per-query).
    score: float | None = None
    rank: int | None = None

    # Stage 4: semantic ranker relevance score (@search.rerankerScore).
    # Present only when the query used query_type="semantic"; None
    # otherwise (including all Stage 1-3 non-reranked retrieval). Kept
    # separate from `score` - both are preserved, neither replaces the
    # other.
    reranker_score: float | None = None


@dataclass
class RetrievalResult:
    """The full outcome of one retrieval call."""

    query: str
    results: list[RetrievedChunk] = field(default_factory=list)
    applied_filter: str | None = None
    top_k: int = 0
