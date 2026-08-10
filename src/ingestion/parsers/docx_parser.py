"""DOCX parsing: document-order traversal preserving heading hierarchy and tables."""

from __future__ import annotations

from pathlib import Path

from src.ingestion.models import ParsedDocument, ParsedElement
from src.ingestion.parsers.base import BaseParser
from src.ingestion.utils.logging_config import get_logger
from src.ingestion.utils.text_utils import normalize_text

logger = get_logger(__name__)

try:
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "python-docx is required for DOCX parsing. Install with: pip install python-docx"
    ) from exc


class DocxParser(BaseParser):
    """Parses DOCX files into heading-scoped paragraphs and tables, in document order."""

    def parse(self, path: Path) -> ParsedDocument:
        """
        Parse a DOCX file.

        Walks the document body in true reading order (paragraphs and tables
        interleaved as authored) so that a table appearing under a specific
        heading is correctly attributed to that section.

        Args:
            path: Path to the .docx file.

        Returns:
            ParsedDocument with warnings recorded (not raised) for
            recoverable issues such as an empty document.
        """
        if not path.exists():
            raise FileNotFoundError(f"DOCX not found: {path}")

        warnings: list[str] = []
        elements: list[ParsedElement] = []

        try:
            document = docx.Document(str(path))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to open DOCX %s: %s", path, exc)
            metadata = self._build_base_metadata(path, "docx", header_text=path.name)
            metadata.parse_status = "failed"
            return ParsedDocument(
                metadata=metadata,
                elements=[],
                parse_warnings=[f"Unrecoverable parse error: {exc}"],
            )

        # Section stack: (level, text) - used to build a "Heading1 > Heading2" path.
        section_stack: list[tuple[int, str]] = []
        front_matter_chunks: list[str] = []

        body = document.element.body
        for child in body.iterchildren():
            if child.tag == qn("w:p"):
                paragraph = Paragraph(child, document)
                self._handle_paragraph(paragraph, section_stack, elements, front_matter_chunks)
            elif child.tag == qn("w:tbl"):
                table = Table(child, document)
                self._handle_table(table, section_stack, elements, warnings)
            # Other body-level elements (sectPr, etc.) are intentionally ignored.

        metadata = self._build_base_metadata(
            path, "docx", header_text="\n".join(front_matter_chunks)[:2000]
        )

        text_elements = [e for e in elements if e.element_type in ("paragraph", "heading")]
        if not text_elements and not any(e.element_type == "table" for e in elements):
            warnings.append("Document contains no extractable paragraphs or tables.")
            metadata.parse_status = "failed"
        elif warnings:
            metadata.parse_status = "partial"

        return ParsedDocument(metadata=metadata, elements=elements, parse_warnings=warnings)

    @staticmethod
    def _heading_level(paragraph: "Paragraph") -> int | None:
        style_name = (paragraph.style.name or "") if paragraph.style else ""
        if style_name.lower().startswith("heading"):
            digits = "".join(ch for ch in style_name if ch.isdigit())
            return int(digits) if digits else 1
        if style_name.lower() in ("title",):
            return 0
        return None

    def _handle_paragraph(
        self,
        paragraph: "Paragraph",
        section_stack: list[tuple[int, str]],
        elements: list[ParsedElement],
        front_matter_chunks: list[str],
    ) -> None:
        text = normalize_text(paragraph.text)
        if not text:
            return

        if len(front_matter_chunks) < 20:
            front_matter_chunks.append(text)

        level = self._heading_level(paragraph)
        if level is not None:
            # Pop any deeper/equal-level headings off the stack, then push this one.
            while section_stack and section_stack[-1][0] >= level:
                section_stack.pop()
            section_stack.append((level, text))
            section_path = " > ".join(t for _, t in section_stack)
            elements.append(
                ParsedElement(
                    element_type="heading",
                    text=text,
                    section=section_path,
                    heading_level=level,
                )
            )
        else:
            section_path = " > ".join(t for _, t in section_stack) or None
            elements.append(
                ParsedElement(element_type="paragraph", text=text, section=section_path)
            )

    def _handle_table(
        self,
        table: "Table",
        section_stack: list[tuple[int, str]],
        elements: list[ParsedElement],
        warnings: list[str],
    ) -> None:
        try:
            rows = [[normalize_text(cell.text) for cell in row.cells] for row in table.rows]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read a table: %s", exc)
            warnings.append(f"Failed to read a table: {exc}")
            return

        if not rows or not any(any(cell for cell in row) for row in rows):
            return

        section_path = " > ".join(t for _, t in section_stack) or None
        elements.append(
            ParsedElement(
                element_type="table",
                text="",
                section=section_path,
                table_data=rows,
            )
        )
