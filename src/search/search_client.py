"""Azure AI Search client construction (no hard-coded credentials)."""

from __future__ import annotations

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient

from src.config import Settings


def get_index_client(settings: Settings) -> SearchIndexClient:
    """Client for index schema management (create/update)."""
    return SearchIndexClient(
        endpoint=settings.search_endpoint, credential=AzureKeyCredential(settings.search_api_key)
    )


def get_search_client(settings: Settings) -> SearchClient:
    """Client for document upload/query against a specific index."""
    return SearchClient(
        endpoint=settings.search_endpoint,
        index_name=settings.search_index_name,
        credential=AzureKeyCredential(settings.search_api_key),
    )
