"""PDF parsing: page-aware text + table extraction with lightweight section detection."""

from __future__ import annotations

from pathlib import Path

from src.ingestion.models import ParsedDocument, ParsedElement
from src.ingestion.parsers.base import BaseParser
from src.ingestion.utils.logging_config import get_logger
from src.ingestion.utils.text_utils import is_probably_heading, normalize_text

logger = get_logger(__name__)

try:
    import pdfplumber
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "pdfplumber is required for PDF parsing. Install with: pip install pdfplumber"
    ) from exc


class PdfParser(BaseParser):
    """Parses PDF files into page-scoped text elements and table elements."""

    def parse(self, path: Path) -> ParsedDocument:
        """
        Parse a PDF file.

        Extracts, per page: body text (split into paragraph-like elements with
        a simple heading heuristic) and any tables (kept separate from prose).

        Args:
            path: Path to the .pdf file.

        Returns:
            ParsedDocument. If the PDF is encrypted, corrupt, or contains no
            extractable text (e.g. scanned images with no OCR layer), the
            document is returned with ``parse_status="failed"`` or
            ``"partial"`` and explanatory warnings rather than raising.
        """
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        warnings: list[str] = []
        elements: list[ParsedElement] = []
        current_section: str | None = None
        first_page_text = ""

        try:
            with pdfplumber.open(path) as pdf:
                if len(pdf.pages) == 0:
                    warnings.append("PDF has zero pages.")

                for page_index, page in enumerate(pdf.pages, start=1):
                    elements_before = len(elements)
                    current_section = self._process_page(
                        page, page_index, elements, warnings, current_section
                    )
                    if page_index == 1:
                        # Accumulate ALL text-bearing elements produced from
                        # page 1 (not just the last one), mirroring
                        # DocxParser's front-matter handling, so a labeled
                        # version/effective-date header anywhere on the
                        # first page is visible to metadata extraction.
                        first_page_text = "\n".join(
                            e.text for e in elements[elements_before:] if e.text
                        )

        except Exception as exc:  # noqa: BLE001 - we want to catch and record any pdfplumber failure
            logger.error("Failed to open/parse PDF %s: %s", path, exc)
            metadata = self._build_base_metadata(path, "pdf", header_text=path.name)
            metadata.parse_status = "failed"
            return ParsedDocument(
                metadata=metadata,
                elements=[],
                parse_warnings=[f"Unrecoverable parse error: {exc}"],
            )

        metadata = self._build_base_metadata(path, "pdf", header_text=first_page_text[:2000])

        text_element_count = sum(1 for e in elements if e.element_type in ("paragraph", "heading"))
        if text_element_count == 0:
            warnings.append(
                "No extractable text found on any page - this PDF is likely scanned/image-only "
                "and requires OCR (out of scope for this ingestion layer)."
            )
            metadata.parse_status = "failed" if not elements else "partial"
        elif warnings:
            metadata.parse_status = "partial"

        return ParsedDocument(metadata=metadata, elements=elements, parse_warnings=warnings)

    def _process_page(
        self,
        page,
        page_index: int,
        elements: list[ParsedElement],
        warnings: list[str],
        current_section: str | None,
    ) -> str | None:
        """Extract text paragraphs and tables from a single page, appending to ``elements``."""
        # Section carried over from the previous page. Used as the fallback
        # for a table when no heading precedes it on THIS page (e.g. a table
        # is the very first thing on the page).
        incoming_section = current_section

        try:
            tables = page.find_tables() or []
        except Exception as exc:  # noqa: BLE001
            logger.warning("Table extraction failed on page %d: %s", page_index, exc)
            warnings.append(f"Table extraction failed on page {page_index}: {exc}")
            tables = []

        # Exclude each table's bounding box before extracting prose text, rather
        # than trying to string-match cell contents afterward. Short cell values
        # (e.g. "2", "5", "10") are substrings of unrelated numbers elsewhere on
        # the page ("$29", "99.5%"), so text-based removal corrupts legitimate
        # prose; geometric exclusion is exact regardless of cell value length.
        text_page = page
        for table in tables:
            try:
                text_page = text_page.outside_bbox(table.bbox)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not exclude table bbox on page %d: %s", page_index, exc
                )

        try:
            raw_text = text_page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("Text extraction failed on page %d: %s", page_index, exc)
            warnings.append(f"Text extraction failed on page {page_index}: {exc}")
            raw_text = ""

        table_rows = [table.extract() for table in tables]

        # --- unchanged: prose/heading pass ---
        cleaned = normalize_text(raw_text)
        for line in cleaned.split("\n"):
            line = line.strip()
            if not line:
                continue
            if is_probably_heading(line):
                current_section = line
                elements.append(
                    ParsedElement(
                        element_type="heading",
                        text=line,
                        section=current_section,
                        page_number=page_index,
                    )
                )
            else:
                elements.append(
                    ParsedElement(
                        element_type="paragraph",
                        text=line,
                        section=current_section,
                        page_number=page_index,
                    )
                )

        # --- new: positional heading lookup, used only for table assignment ---
        # This is a separate, read-only pass over the same (table-excluded)
        # text_page and does not affect the elements appended above.
        heading_positions: list[tuple[float, str]] = []
        try:
            for line_obj in text_page.extract_text_lines() or []:
                line_text = normalize_text(line_obj.get("text", "")).strip()
                if line_text and is_probably_heading(line_text):
                    heading_positions.append((line_obj["top"], line_text))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not determine heading positions on page %d: %s", page_index, exc
            )
            heading_positions = []

        for table_index, (table, table_data) in enumerate(zip(tables, table_rows)):
            if not table_data or not any(any(cell for cell in row) for row in table_data):
                continue
            normalized_table = [
                [normalize_text(cell) if cell else "" for cell in row] for row in table_data
            ]

            # Safe fallback if positional info is unavailable: old page-wide
            # behavior (matches pre-fix behavior only in that rare case).
            table_section = current_section
            try:
                table_top = table.bbox[1]
                preceding = [
                    (top, section) for top, section in heading_positions if top < table_top
                ]
                if preceding:
                    # nearest preceding heading = largest top that's still
                    # above the table
                    table_section = max(preceding, key=lambda item: item[0])[1]
                else:
                    # No heading above the table on this page -> use the
                    # section carried over from the previous page, not the
                    # page-final current_section (which may reflect headings
                    # that occur AFTER the table on this same page).
                    table_section = incoming_section
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not compute positional section for table on page %d: %s",
                    page_index,
                    exc,
                )

            elements.append(
                ParsedElement(
                    element_type="table",
                    text="",  # rendered later by the chunker from table_data
                    section=table_section,
                    page_number=page_index,
                    table_data=normalized_table,
                    extra={"table_index": table_index},
                )
            )

        return current_section
