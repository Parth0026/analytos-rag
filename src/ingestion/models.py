"""
Typed data contracts used across the ingestion layer.

These are deliberately plain dataclasses (not pydantic) to keep this layer
dependency-light. They convert cleanly to dict/JSON via ``to_dict()`` for
handing off to the embedding / indexing stage.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Optional

DocumentType = Literal["pdf", "docx", "xlsx"]
ParseStatus = Literal["success", "partial", "failed"]
ElementType = Literal["heading", "paragraph", "table", "row_group", "sheet_summary"]
ContentType = Literal["text", "table", "table_row_group", "sheet_summary"]


def _json_safe(value: Any) -> Any:
    """Recursively convert dataclass/date values into JSON-serializable types."""
    if isinstance(value, date):
        return value.isoformat()
    if dataclasses.is_dataclass(value):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@dataclass
class DocumentMetadata:
    """Document-level metadata, later flattened onto every chunk of that document."""

    document_id: str
    document_name: str
    document_type: DocumentType
    source: str
    department: Optional[str] = None
    version: Optional[str] = None
    effective_date: Optional[date] = None
    is_current: Optional[bool] = None
    parse_status: ParseStatus = "success"
    file_hash: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dataclasses.asdict(self))


@dataclass
class ParsedElement:
    """
    An intermediate, format-agnostic unit produced by a parser.

    A parser emits a flat, ordered list of these (in document reading order).
    The chunker is the only component that groups them into `Chunk`s.
    """

    element_type: ElementType
    text: str
    section: Optional[str] = None
    heading_level: Optional[int] = None
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None
    row_range: Optional[tuple[int, int]] = None
    table_data: Optional[list[list[str]]] = None  # raw rows, header included at [0]
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Full result of parsing one source file, before chunking."""

    metadata: DocumentMetadata
    elements: list[ParsedElement] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    """
    Final, self-contained unit of retrievable content.

    This is the object handed off to the embedding + Azure AI Search stage.
    """

    chunk_id: str
    document_id: str
    content: str
    content_type: ContentType
    chunk_index: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dataclasses.asdict(self))
