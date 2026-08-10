"""Stage 3/4 retrieval layer: hybrid (BM25 + vector) search, with optional
Azure AI Search semantic reranking, against the existing `analytos-chunks`
Azure AI Search index.

Design notes
------------
- A single `SearchClient.search()` call is made with both `search_text`
  and `vector_queries` set. Azure AI Search fuses the BM25 ranking and
  the vector ranking server-side via Reciprocal Rank Fusion (RRF) when
  both are present in one request in the installed SDK/API version.
  Nothing is combined or reranked client-side; the fused `@search.score`
  returned by the service is used as-is.
- Stage 4 (optional): when `rerank=True`, the same call additionally
  passes `query_type="semantic"` and `semantic_configuration_name`, so
  Azure applies its semantic ranker over the RRF-fused candidate set in
  that same request. No client-side reranking math is implemented -
  Azure performs BM25 + vector -> RRF -> semantic ranking entirely
  server-side; this module only sets the request parameters and reads
  back `@search.rerankerScore` alongside the existing `@search.score`.
- Candidate pool vs. final results: when reranking, the vector query's
  `k_nearest_neighbors` is set to `candidate_k` (a wider pool for the
  semantic ranker to work over) while `top` stays at the caller's
  requested `top_k` (the final number of results returned). When not
  reranking, both remain equal to `top_k`, unchanged from Stage 3.
- Raw Azure SDK result dicts are never returned to callers. Every hit is
  mapped into `RetrievedChunk` (see models.py).
- Metadata filters are built through `build_odata_filter`, which only
  accepts a fixed, named set of fields - arbitrary field names or raw
  OData fragments can never be injected.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery

from src.ingestion.utils.logging_config import get_logger
from src.search.models import RetrievalResult, RetrievedChunk
from src.search.query_embedder import QueryEmbedder

logger = get_logger(__name__)

# Must match index_schema.SEMANTIC_CONFIG_NAME (the name baked into the
# index's semantic configuration at creation time). Kept as an
# independently-defined literal here rather than cross-imported, matching
# the existing precedent of Settings.search_index_name's default
# ("analytos-chunks") mirroring indexer.py's index name independently.
# Callers that construct Settings from the environment should pass
# settings.semantic_config_name through explicitly rather than relying on
# this default staying in sync by coincidence.
_DEFAULT_SEMANTIC_CONFIG_NAME = "analytos-semantic-config"

# Default candidate pool size for the vector side of the query when
# semantic reranking is enabled. Wider than the typical final top_k so
# the semantic ranker has a meaningful pool to reorder rather than just
# reranking the same handful of results the caller would have gotten
# anyway. 50 follows Microsoft's own documented guidance for hybrid +
# semantic ranking scenarios.
_DEFAULT_CANDIDATE_K = 50

# Fields to request back from Azure Search. content_vector is deliberately
# excluded - it's large, write-only from the retrieval layer's perspective,
# and never needed by callers.
_SELECT_FIELDS = [
    "chunk_id",
    "document_id",
    "content",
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
]

# The only metadata fields retrieval is allowed to filter on. Keeping this
# as an explicit allow-list (rather than accepting an arbitrary dict) is
# what makes the filter builder safe: no caller-supplied field name can
# ever reach the OData string.
_ALLOWED_FILTER_FIELDS = (
    "department",
    "document_type",
    "is_current",
    "version",
    "content_type",
)


class RetrievalError(RuntimeError):
    """Raised when the underlying Azure Search call fails."""


def _escape_odata_string(value: str) -> str:
    """Escape a string for safe inclusion in a single-quoted OData literal.

    OData escapes an embedded single quote by doubling it, e.g. the value
    O'Brien becomes 'O''Brien'. This is the only transformation applied -
    values are never otherwise interpolated or evaluated.
    """
    return value.replace("'", "''")


def _render_filter_value(field_name: str, value: Any) -> str:
    if isinstance(value, bool):
        # NOTE: bool must be checked before int, since bool is an int
        # subclass in Python - True/False must not enter the int branch.
        return "true" if value else "false"
    if isinstance(value, str):
        return f"'{_escape_odata_string(value)}'"
    raise TypeError(
        f"Unsupported filter value type for field '{field_name}': {type(value).__name__}. "
        "Expected str or bool."
    )


def build_odata_filter(
    *,
    department: str | None = None,
    document_type: str | None = None,
    is_current: bool | None = None,
    version: str | None = None,
    content_type: str | None = None,
) -> str | None:
    """Build a safe OData filter expression from named, typed keyword arguments.

    Only the fixed set of fields in `_ALLOWED_FILTER_FIELDS` can ever be
    filtered on, since they are the only accepted parameters - there is no
    code path that accepts an arbitrary field name or raw filter string.
    A field is omitted entirely when its value is None (as opposed to
    being rendered as `field eq null`, which is a different, unintended
    query).

    Returns:
        A single OData boolean expression (fields ANDed together), or
        None if no filters were supplied.
    """
    values = {
        "department": department,
        "document_type": document_type,
        "is_current": is_current,
        "version": version,
        "content_type": content_type,
    }

    clauses: list[str] = []
    for field_name in _ALLOWED_FILTER_FIELDS:
        value = values[field_name]
        if value is None:
            continue
        clauses.append(f"{field_name} eq {_render_filter_value(field_name, value)}")

    if not clauses:
        return None
    return " and ".join(clauses)


def _map_hit(hit: dict[str, Any], rank: int) -> RetrievedChunk:
    """Map one raw Azure Search result dict into a RetrievedChunk.

    Uses .get() throughout (never attribute/key access) because the SDK
    returns plain dicts, and any given field may be legitimately absent
    for a chunk (e.g. sheet_name on a PDF-derived chunk, page_number on
    an Excel-derived chunk).
    """
    return RetrievedChunk(
        chunk_id=hit.get("chunk_id"),
        content=hit.get("content"),
        document_id=hit.get("document_id"),
        document_name=hit.get("document_name"),
        document_type=hit.get("document_type"),
        department=hit.get("department"),
        source=hit.get("source"),
        section=hit.get("section"),
        page_number=hit.get("page_number"),
        sheet_name=hit.get("sheet_name"),
        version=hit.get("version"),
        effective_date=hit.get("effective_date"),
        is_current=hit.get("is_current"),
        content_type=hit.get("content_type"),
        chunk_index=hit.get("chunk_index"),
        score=hit.get("@search.score"),
        reranker_score=hit.get("@search.rerankerScore"),
        rank=rank,
    )


class Retriever:
    """Performs hybrid (BM25 + vector, server-side RRF) retrieval, with
    optional Azure AI Search semantic reranking layered on top."""

    def __init__(
        self,
        search_client: SearchClient,
        query_embedder: QueryEmbedder,
        semantic_config_name: str = _DEFAULT_SEMANTIC_CONFIG_NAME,
    ) -> None:
        self._search_client = search_client
        self._query_embedder = query_embedder
        self._semantic_config_name = semantic_config_name

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        rerank: bool = False,
        candidate_k: int = _DEFAULT_CANDIDATE_K,
        department: str | None = None,
        document_type: str | None = None,
        is_current: bool | None = None,
        version: str | None = None,
        content_type: str | None = None,
    ) -> RetrievalResult:
        """Run hybrid retrieval for a natural-language query, optionally
        reranked by Azure AI Search's semantic ranker.

        Args:
            query: The user's natural-language question.
            top_k: Number of final results to return.
            rerank: If True, apply Azure AI Search semantic ranking over
                the hybrid (BM25 + vector + RRF) candidate set before
                returning the top_k results. If False (default), behavior
                is identical to Stage 3: no semantic parameters are sent,
                and the candidate pool equals top_k.
            candidate_k: Only used when rerank=True. Size of the
                candidate pool fed into semantic ranking (via the vector
                query's k_nearest_neighbors) - wider than top_k so the
                reranker has a meaningful pool to reorder. Ignored when
                rerank=False.
            department, document_type, is_current, version, content_type:
                Optional metadata filters (see build_odata_filter).

        Returns:
            A RetrievalResult with up to top_k RetrievedChunk results.
            When rerank=False, ranked by Azure's fused hybrid score
            (@search.score). When rerank=True, ranked by the semantic
            ranker's ordering, with both @search.score and
            @search.rerankerScore preserved on each result. Empty (not
            an error) if there are no matches.

        Raises:
            ValueError: Empty query, invalid top_k, or invalid candidate_k.
            RetrievalError: Query embedding or the Azure Search call failed.
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if rerank and candidate_k < top_k:
            raise ValueError("candidate_k must be >= top_k when rerank=True.")

        try:
            query_vector = self._query_embedder.embed_query(query)
        except ValueError:
            raise
        except Exception as exc:  # embedding failure from the Embedder layer
            raise RetrievalError(f"Query embedding failed: {exc}") from exc

        odata_filter = build_odata_filter(
            department=department,
            document_type=document_type,
            is_current=is_current,
            version=version,
            content_type=content_type,
        )

        # Candidate pool vs. final top_k: when reranking, the vector side
        # requests a wider pool (candidate_k) for the semantic ranker to
        # work over, while `top` below still caps the final response at
        # top_k. When not reranking, this is unchanged from Stage 3 -
        # both equal top_k.
        vector_k = candidate_k if rerank else top_k

        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=vector_k,
            fields="content_vector",
            # weight intentionally left at the SDK default (1.0) - not
            # tuned/exposed until we have an eval dataset to measure against.
        )

        search_kwargs: dict[str, Any] = dict(
            search_text=query,
            search_fields=["content"],
            vector_queries=[vector_query],
            filter=odata_filter,
            select=_SELECT_FIELDS,
            top=top_k,
        )

        if rerank:
            # Azure performs BM25 + vector -> RRF -> semantic ranking
            # entirely server-side once these two parameters are set on
            # the same request that already carries search_text and
            # vector_queries. No client-side reranking math is added here.
            search_kwargs["query_type"] = "semantic"
            search_kwargs["semantic_configuration_name"] = self._semantic_config_name

        try:
            raw_results = self._search_client.search(**search_kwargs)
            hits = list(raw_results)
        except HttpResponseError as exc:
            raise RetrievalError(f"Azure AI Search request failed: {exc}") from exc

        chunks = [_map_hit(hit, rank) for rank, hit in enumerate(hits, start=1)]

        if not chunks:
            logger.info("Retrieval returned no results for query: %r", query)

        return RetrievalResult(
            query=query,
            results=chunks,
            applied_filter=odata_filter,
            top_k=top_k,
        )
