"""
Ingestion pipeline orchestrator.

Discovers documents under a root directory, dispatches each to the right
parser, normalizes and chunks the result, and finally resolves
cross-document `is_current` status. Output is a flat list of `Chunk`
objects ready to be handed to an embedding + Azure AI Search indexing
stage (not implemented here by design).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.ingestion.chunker import Chunker
from src.ingestion.config import IngestionConfig
from src.ingestion.metadata.versioning import VersionResolver
from src.ingestion.models import Chunk, DocumentMetadata, ParsedDocument
from src.ingestion.parsers.base import BaseParser
from src.ingestion.parsers.docx_parser import DocxParser
from src.ingestion.parsers.pdf_parser import PdfParser
from src.ingestion.parsers.xlsx_parser import XlsxParser
from src.ingestion.utils.logging_config import get_logger
from src.ingestion.utils.text_utils import normalize_text

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    """Full output of a pipeline run, useful for reporting/debugging before indexing."""

    chunks: list[Chunk] = field(default_factory=list)
    documents: list[DocumentMetadata] = field(default_factory=list)
    failed_documents: list[tuple[str, str]] = field(default_factory=list)  # (path, reason)

    def summary(self) -> str:
        by_type: dict[str, int] = {}
        for chunk in self.chunks:
            by_type[chunk.content_type] = by_type.get(chunk.content_type, 0) + 1
        lines = [
            f"Documents parsed: {len(self.documents)}",
            f"Documents failed: {len(self.failed_documents)}",
            f"Total chunks: {len(self.chunks)}",
        ]
        for content_type, count in sorted(by_type.items()):
            lines.append(f"  - {content_type}: {count}")
        return "\n".join(lines)


class IngestionPipeline:
    """Orchestrates discovery -> parse -> normalize -> chunk -> version-resolve."""

    def __init__(self, config: IngestionConfig | None = None) -> None:
        self.config = config or IngestionConfig()
        logger.setLevel(self.config.log_level)
        self._parsers: dict[str, BaseParser] = {
            ".pdf": PdfParser(self.config),
            ".docx": DocxParser(self.config),
            ".xlsx": XlsxParser(self.config),
        }
        self._chunker = Chunker(self.config)
        self._version_resolver = VersionResolver()

    def discover_files(self, root: str | Path) -> list[Path]:
        """
        Recursively find all supported files under ``root``.

        Args:
            root: Directory to search (e.g. "data/").

        Returns:
            Sorted list of file paths with a supported extension.
        """
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"Ingestion root does not exist: {root_path}")

        files = [
            p
            for p in root_path.rglob("*")
            if p.is_file()
            and p.suffix.lower() in self.config.supported_extensions
            and not p.name.startswith("~$")  # Office lock files
        ]
        return sorted(files)

    def run(self, root: str | Path) -> IngestionResult:
        """
        Run the full ingestion pipeline over every supported file under ``root``.

        Args:
            root: Directory to recursively ingest (e.g. "data/").

        Returns:
            ``IngestionResult`` containing all chunks, document metadata, and
            any documents that failed to parse.
        """
        files = self.discover_files(root)
        logger.info("Discovered %d file(s) under %s", len(files), root)

        result = IngestionResult()
        parsed_documents: list[ParsedDocument] = []

        for path in files:
            try:
                parsed = self._parse_one(path)
            except Exception as exc:  # noqa: BLE001 - never let one bad file kill the run
                logger.error("Unrecoverable failure parsing %s: %s", path, exc)
                result.failed_documents.append((str(path), str(exc)))
                continue

            parsed_documents.append(parsed)
            result.documents.append(parsed.metadata)
            if parsed.metadata.parse_status == "failed":
                result.failed_documents.append(
                    (str(path), "; ".join(parsed.parse_warnings) or "unknown parse failure")
                )

        # Cross-document resolution must happen after ALL documents are parsed.
        self._version_resolver.resolve(result.documents)

        for parsed in parsed_documents:
            chunks = self._chunker.chunk_document(
                document_id=parsed.metadata.document_id,
                metadata=parsed.metadata,
                elements=parsed.elements,
            )
            result.chunks.extend(chunks)
            logger.info(
                "%s -> %d chunk(s) [status=%s]",
                parsed.metadata.document_name,
                len(chunks),
                parsed.metadata.parse_status,
            )

        logger.info("Ingestion complete.\n%s", result.summary())
        return result

    def _parse_one(self, path: Path) -> ParsedDocument:
        parser = self._parsers.get(path.suffix.lower())
        if parser is None:
            raise ValueError(f"No parser registered for extension: {path.suffix}")

        logger.debug("Parsing %s", path)
        parsed = parser.parse(path)

        # Final normalization pass (parsers already normalize per-element text,
        # this is a defensive second pass in case of future parser changes).
        for element in parsed.elements:
            if element.text:
                element.text = normalize_text(element.text)

        for warning in parsed.parse_warnings:
            logger.warning("[%s] %s", path.name, warning)

        return parsed
