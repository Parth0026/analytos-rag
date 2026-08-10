"""Data models for RAG answer generation."""

from dataclasses import dataclass


@dataclass
class Citation:
    """Citation pointing to a retrieved chunk."""
    number: int
    chunk_id: str
    document_name: str
    section: str
    page_number: int | None
    sheet_name: str | None


@dataclass
class GeneratedAnswer:
    """Complete RAG-generated answer with citations."""
    query: str
    answer: str
    citations: list[Citation]
    model: str
    grounded: bool