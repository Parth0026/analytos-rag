"""
Thin wrapper around Azure OpenAI embeddings (v1 API): batches requests and
retries transient failures (rate limits, timeouts) with exponential backoff.

Azure OpenAI's v1 API (as opposed to the legacy deployment-path API) is
accessed via the plain ``OpenAI`` client pointed at a ``base_url`` ending in
``/openai/v1`` - not via ``AzureOpenAI``, which builds a different
(deployment-path + api-version) URL scheme and 404s against a v1 endpoint.
"""

from __future__ import annotations

import time

from openai import APIError, OpenAI, RateLimitError

from src.config import Settings
from src.ingestion.utils.logging_config import get_logger

logger = get_logger(__name__)


def _normalize_v1_base_url(endpoint: str) -> str:
    """
    Ensure ``endpoint`` ends in exactly one ``/openai/v1`` segment.

    AZURE_OPENAI_ENDPOINT may already include ``/openai/v1`` (current Azure
    AI Foundry convention) or may be a bare resource endpoint - support both
    without ever duplicating the suffix.
    """
    normalized = endpoint.rstrip("/")
    if not normalized.endswith("/openai/v1"):
        normalized = f"{normalized}/openai/v1"
    return normalized


class Embedder:
    """Generates embedding vectors for chunk text via an Azure OpenAI deployment."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = OpenAI(
            base_url=_normalize_v1_base_url(settings.openai_endpoint),
            api_key=settings.openai_api_key,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts, batching requests rather than calling the API
        once per chunk, and retrying on transient errors.

        Args:
            texts: Chunk content strings, in order.

        Returns:
            A list of embedding vectors, same order and length as ``texts``.

        Raises:
            RuntimeError: If a batch fails after all retries are exhausted.
        """
        vectors: list[list[float]] = []
        batch_size = self.settings.embedding_batch_size

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embed_batch_with_retry(batch, start))

        return vectors

    def _embed_batch_with_retry(self, batch: list[str], batch_start: int) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                response = self._client.embeddings.create(
                    model=self.settings.embedding_deployment, input=batch
                )
                # Azure OpenAI preserves input order in response.data.
                return [item.embedding for item in response.data]
            except (RateLimitError, APIError) as exc:
                last_exc = exc
                wait = self.settings.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Embedding batch starting at index %d failed (attempt %d/%d): %s. "
                    "Retrying in %.1fs.",
                    batch_start,
                    attempt,
                    self.settings.max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"Failed to embed batch starting at index {batch_start} after "
            f"{self.settings.max_retries} attempts: {last_exc}"
        )
