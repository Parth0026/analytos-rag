"""
Central configuration for the ingestion layer.

Kept as a single dataclass so chunk sizes, department mappings, and other
tunables live in one place instead of being scattered across parsers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Departments the assignment's knowledge base is organized by. Used to infer
# `department` from a document's folder path. Matching is case-insensitive
# and tolerant of the folder being named exactly this or containing it.
DEFAULT_DEPARTMENTS: tuple[str, ...] = ("HR", "Finance", "IT", "Sales", "Legal")


@dataclass
class IngestionConfig:
    """All tunable knobs for parsing, normalization, and chunking."""

    # --- Chunking (token counts, approximated with tiktoken's cl100k_base) ---
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 60
    min_chunk_tokens: int = 20  # drop/merge slivers smaller than this where possible

    # Excel-specific: how many data rows to bundle into one row-group chunk.
    # The actual number used per chunk may be smaller if the token budget is hit.
    max_rows_per_chunk: int = 25

    # Table chunking (PDF/DOCX extracted tables rendered to markdown)
    max_table_tokens: int = 500

    # --- Departments known in this knowledge base ---
    known_departments: tuple[str, ...] = field(default_factory=lambda: DEFAULT_DEPARTMENTS)

    # --- Tokenizer used purely for length estimation (not for the LLM call) ---
    tokenizer_encoding: str = "cl100k_base"

    # --- File discovery ---
    supported_extensions: tuple[str, ...] = (".pdf", ".docx", ".xlsx")

    # --- Logging ---
    log_level: str = "INFO"
