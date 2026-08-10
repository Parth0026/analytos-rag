"""Configuration for Stage 2 (embeddings + Azure AI Search indexing),
Stage 4 (semantic reranking), and Stage 5 (RAG generation).

All values come from environment variables (loaded via python-dotenv if a
.env file is present) - credentials are never hard-coded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


class MissingConfigError(RuntimeError):
    """Raised when a required environment variable is not set."""


def _require_env(name: str) -> str:
    """Return a required environment variable or raise an error."""
    value = os.environ.get(name)

    if not value:
        raise MissingConfigError(
            f"Required environment variable '{name}' is not set. "
            "Check your .env file / deployment environment."
        )

    return value


@dataclass
class Settings:
    """Application configuration."""

    # ------------------------------------------------------------------
    # Azure AI Search
    # ------------------------------------------------------------------
    search_endpoint: str
    search_api_key: str
    search_index_name: str = "analytos-chunks"

    # ------------------------------------------------------------------
    # Azure AI Search: Stage 4 semantic ranker
    # ------------------------------------------------------------------
    semantic_config_name: str = "analytos-semantic-config"

    # ------------------------------------------------------------------
    # Azure OpenAI: Embeddings
    # ------------------------------------------------------------------
    openai_endpoint: str = ""
    openai_api_key: str = ""
    embedding_deployment: str = "text-embedding-3-large"
    embedding_dimensions: int = 3072
    openai_api_version: str = "2024-06-01"

    # ------------------------------------------------------------------
    # Microsoft Foundry: Chat / Generation
    # ------------------------------------------------------------------
    chat_endpoint: str = ""
    chat_api_key: str = ""
    chat_deployment: str = "gpt-4.1-mini"

    # ------------------------------------------------------------------
    # Batching / resilience
    # ------------------------------------------------------------------
    embedding_batch_size: int = 16
    upload_batch_size: int = 100
    max_retries: int = 5
    retry_backoff_seconds: float = 2.0

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from environment variables."""

        return cls(
            # ----------------------------------------------------------
            # Azure AI Search
            # ----------------------------------------------------------
            search_endpoint=_require_env(
                "AZURE_SEARCH_ENDPOINT"
            ),
            search_api_key=_require_env(
                "AZURE_SEARCH_API_KEY"
            ),
            search_index_name=os.environ.get(
                "AZURE_SEARCH_INDEX_NAME",
                "analytos-chunks",
            ),
            semantic_config_name=os.environ.get(
                "AZURE_SEARCH_SEMANTIC_CONFIG_NAME",
                "analytos-semantic-config",
            ),

            # ----------------------------------------------------------
            # Azure OpenAI: Embeddings
            # ----------------------------------------------------------
            openai_endpoint=_require_env(
                "AZURE_OPENAI_ENDPOINT"
            ),
            openai_api_key=_require_env(
                "AZURE_OPENAI_API_KEY"
            ),
            embedding_deployment=os.environ.get(
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
                "text-embedding-3-large",
            ),
            embedding_dimensions=int(
                os.environ.get(
                    "AZURE_OPENAI_EMBEDDING_DIMENSIONS",
                    "3072",
                )
            ),
            openai_api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                "2024-06-01",
            ),

            # ----------------------------------------------------------
            # Microsoft Foundry: Chat / Generation
            # ----------------------------------------------------------
            chat_endpoint=_require_env(
                "AZURE_OPENAI_CHAT_ENDPOINT"
            ),
            chat_api_key=_require_env(
                "AZURE_OPENAI_CHAT_API_KEY"
            ),
            chat_deployment=os.environ.get(
                "AZURE_OPENAI_CHAT_DEPLOYMENT",
                "gpt-4.1-mini",
            ),

            # ----------------------------------------------------------
            # Batching / resilience
            # ----------------------------------------------------------
            embedding_batch_size=16,
            upload_batch_size=100,
            max_retries=5,
            retry_backoff_seconds=2.0,
        )