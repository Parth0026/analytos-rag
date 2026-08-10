"""Abstract base class all format-specific parsers implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from src.ingestion.config import IngestionConfig
from src.ingestion.metadata.department import infer_department
from src.ingestion.metadata.versioning import extract_effective_date, extract_version
from src.ingestion.models import DocumentMetadata, DocumentType, ParsedDocument
from src.ingestion.utils.hashing import hash_file_contents, make_document_id


class BaseParser(ABC):
    """
    Common interface for all parsers.

    A parser's only job is: given a file path, produce a ``ParsedDocument``
    containing document-level metadata and an ordered list of
    ``ParsedElement`` objects (headings, paragraphs, tables, row-groups).
    Parsers must never raise on recoverable issues (corrupt page, unreadable
    sheet) - they should log a warning, record it in
    ``ParsedDocument.parse_warnings``, and continue with whatever content
    could be extracted. They may raise for genuinely unrecoverable errors
    (e.g. file does not exist), which the pipeline catches and records as a
    failed document.
    """

    def __init__(self, config: IngestionConfig) -> None:
        self.config = config

    @abstractmethod
    def parse(self, path: Path) -> ParsedDocument:
        """
        Parse a single source file.

        Args:
            path: Absolute or relative path to the file.

        Returns:
            A ``ParsedDocument`` with metadata and extracted elements.

        Raises:
            FileNotFoundError: If the file does not exist.
            Exception: For unrecoverable parse errors (caller handles this).
        """
        raise NotImplementedError

    def _build_base_metadata(
        self, path: Path, document_type: DocumentType, header_text: str = ""
    ) -> DocumentMetadata:
        """
        Build the document-level metadata common to every parser.

        Args:
            path: Path to the source file.
            document_type: One of "pdf", "docx", "xlsx".
            header_text: Filename plus, if available, the first chunk of body
                text (e.g. first page or first N paragraphs) - used to look
                for a labeled version/effective date. Callers should pass
                whatever "front matter" text they have already extracted to
                avoid a second file read.

        Returns:
            A populated ``DocumentMetadata`` (``is_current`` left as None -
            resolved later, across the whole corpus, by ``VersionResolver``).
        """
        file_hash = hash_file_contents(path)
        document_id = make_document_id(path, file_hash)
        department = infer_department(path, self.config.known_departments)

        search_text = f"{path.name}\n{header_text}"
        version = extract_version(search_text)
        effective_date = extract_effective_date(search_text)

        return DocumentMetadata(
            document_id=document_id,
            document_name=path.name,
            document_type=document_type,
            source=str(path),
            department=department,
            version=version,
            effective_date=effective_date,
            is_current=None,
            file_hash=file_hash,
        )
