"""
Document ingestion layer for the Analytos Enterprise Knowledge Assistant.

This package is responsible for turning raw source documents (PDF, DOCX,
XLSX) into normalized, structure-aware, metadata-rich chunks that are ready
to be handed to an embedding + Azure AI Search indexing pipeline.

This package deliberately does NOT:
    - Call any embedding model
    - Create or write to an Azure AI Search index
    - Render any UI

Public entry point:
    >>> from src.ingestion.pipeline import IngestionPipeline
    >>> from src.ingestion.config import IngestionConfig
    >>> pipeline = IngestionPipeline(IngestionConfig())
    >>> chunks = pipeline.run("data/")
"""

from src.ingestion.models import (
    Chunk,
    DocumentMetadata,
    ParsedDocument,
    ParsedElement,
)
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.config import IngestionConfig

__all__ = [
    "Chunk",
    "DocumentMetadata",
    "ParsedDocument",
    "ParsedElement",
    "IngestionPipeline",
    "IngestionConfig",
]
