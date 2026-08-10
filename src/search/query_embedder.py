"""Query-time embedding for retrieval.

This is a thin adapter over the existing `Embedder` (src/embeddings/embedder.py) -
it does not construct a second Azure OpenAI client or configuration. Chunk
embedding (Stage 2) and query embedding (Stage 3) go through the exact same
Embedder instance, so both use identical model/deployment/dimension settings
by construction rather than by convention.
"""

from __future__ import annotations

from src.embeddings.embedder import Embedder


class QueryEmbedder:
    """Embeds a single user query using the existing Embedder."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def embed_query(self, query: str) -> list[float]:
        """Embed one query string into a vector.

        Args:
            query: The natural-language user query.

        Returns:
            The embedding vector (3072-dim for text-embedding-3-large).

        Raises:
            ValueError: If the query is empty or whitespace-only.
            RuntimeError: Propagated from Embedder if the embedding call
                fails after all retries (see Embedder.embed_texts).
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        # embed_texts is batch-shaped (list in, list out); a query is a
        # batch of one. We reuse it as-is rather than adding a parallel
        # single-text code path to the Embedder.
        vectors = self._embedder.embed_texts([query])
        return vectors[0]
