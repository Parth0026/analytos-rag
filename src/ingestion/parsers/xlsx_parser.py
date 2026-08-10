"""
XLSX parsing: sheet-by-sheet, streaming, row/column-context-preserving.

Design notes:
    - Uses openpyxl in read_only + data_only mode to stay memory-safe on
      large workbooks and to read cached formula *values* rather than
      formula strings.
    - Merged cells are resolved (the top-left value is propagated to all
      cells in the merged range) so downstream text doesn't show blanks.
    - Header row detection is heuristic: the first row with a majority of
      non-empty, non-numeric-looking cells is treated as the header. This
      is intentionally conservative - if no confident header is found, we
      fall back to positional column labels ("Column 1", "Column 2", ...).
    - Row grouping into chunks happens here (not in the generic chunker)
      because "how many rows fit together sensibly" is a sheet-shape
      decision the chunker shouldn't need to know about. The generic
      chunker still enforces the final token budget on the resulting text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.ingestion.models import ParsedDocument, ParsedElement
from src.ingestion.parsers.base import BaseParser
from src.ingestion.utils.logging_config import get_logger
from src.ingestion.utils.text_utils import normalize_text

logger = get_logger(__name__)

try:
    import openpyxl
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "openpyxl is required for XLSX parsing. Install with: pip install openpyxl"
    ) from exc


def _cell_to_str(value: Any) -> str:
    if value is None:
        return ""
    return normalize_text(str(value))


class XlsxParser(BaseParser):
    """Parses Excel workbooks into sheet-summary and row-group elements."""

    def parse(self, path: Path) -> ParsedDocument:
        """
        Parse an XLSX workbook.

        Args:
            path: Path to the .xlsx file.

        Returns:
            ParsedDocument. Hidden and fully empty sheets are skipped (with a
            warning); a workbook with zero usable sheets is marked "failed".
        """
        if not path.exists():
            raise FileNotFoundError(f"XLSX not found: {path}")

        warnings: list[str] = []
        elements: list[ParsedElement] = []

        try:
            workbook = openpyxl.load_workbook(
                filename=str(path), read_only=True, data_only=True
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to open workbook %s: %s", path, exc)
            metadata = self._build_base_metadata(path, "xlsx", header_text=path.name)
            metadata.parse_status = "failed"
            return ParsedDocument(
                metadata=metadata,
                elements=[],
                parse_warnings=[f"Unrecoverable parse error: {exc}"],
            )

        usable_sheets = 0
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            if sheet.sheet_state != "visible":
                warnings.append(f"Skipped hidden sheet '{sheet_name}'.")
                continue
            try:
                sheet_elements = self._process_sheet(sheet, sheet_name, warnings)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to process sheet '%s': %s", sheet_name, exc)
                warnings.append(f"Failed to process sheet '{sheet_name}': {exc}")
                continue
            if sheet_elements:
                elements.extend(sheet_elements)
                usable_sheets += 1
            else:
                warnings.append(f"Sheet '{sheet_name}' is empty; skipped.")

        workbook.close()

        metadata = self._build_base_metadata(path, "xlsx", header_text=path.name)
        if usable_sheets == 0:
            warnings.append("Workbook contains no usable (visible, non-empty) sheets.")
            metadata.parse_status = "failed"
        elif warnings:
            metadata.parse_status = "partial"

        return ParsedDocument(metadata=metadata, elements=elements, parse_warnings=warnings)

    def _process_sheet(
        self, sheet, sheet_name: str, warnings: list[str]
    ) -> list[ParsedElement]:
        """Read a single sheet, detect its header row, and build summary + row-group elements."""
        # Capture merge ranges up front (top-left cell holds the value; the rest read as None).
        try:
            merge_ranges = list(sheet.merged_cells.ranges)
        except Exception:  # noqa: BLE001 - merged_cells not always available on every sheet type
            merge_ranges = []

        # Read all rows (values_only=False so we can resolve merged cells by coordinate),
        # tracking the raw grid so blank merged cells can be back-filled from their
        # range's top-left value.
        raw_grid: dict[int, dict[int, Any]] = {}
        max_row_seen = 0
        max_col_seen = 0
        non_empty_row_count = 0
        for row_cells in sheet.iter_rows():
            row_has_value = False
            for cell in row_cells:
                if cell.value is not None:
                    row_has_value = True
                    raw_grid.setdefault(cell.row, {})[cell.column] = cell.value
                    max_row_seen = max(max_row_seen, cell.row)
                    max_col_seen = max(max_col_seen, cell.column)
            if row_has_value:
                non_empty_row_count += 1
            if non_empty_row_count > 200_000:
                warnings.append(
                    f"Sheet '{sheet_name}' exceeds 200,000 non-empty rows; truncated."
                )
                break

        if not raw_grid:
            return []

        # Back-fill merged ranges from their top-left value.
        for merge_range in merge_ranges:
            top_left_value = raw_grid.get(merge_range.min_row, {}).get(merge_range.min_col)
            if top_left_value is None:
                continue
            for r in range(merge_range.min_row, merge_range.max_row + 1):
                for c in range(merge_range.min_col, merge_range.max_col + 1):
                    raw_grid.setdefault(r, {}).setdefault(c, top_left_value)

        rows: list[list[str]] = []
        for r in range(1, max_row_seen + 1):
            row_dict = raw_grid.get(r, {})
            str_row = [_cell_to_str(row_dict.get(c)) for c in range(1, max_col_seen + 1)]
            if any(cell for cell in str_row):
                rows.append(str_row)

        if not rows:
            return []

        header_row_index, headers = self._detect_header(rows)
        data_rows = rows[header_row_index + 1 :]

        elements: list[ParsedElement] = []

        summary_text = self._build_sheet_summary(sheet_name, headers, data_rows)
        elements.append(
            ParsedElement(
                element_type="sheet_summary",
                text=summary_text,
                sheet_name=sheet_name,
                row_range=(header_row_index + 1, header_row_index + len(data_rows)),
            )
        )

        max_rows = self.config.max_rows_per_chunk
        for start in range(0, len(data_rows), max_rows):
            group = data_rows[start : start + max_rows]
            first_row_number = header_row_index + 2 + start  # +2: 1-indexed, plus header row
            last_row_number = first_row_number + len(group) - 1
            group_text = self._render_row_group(headers, group, sheet_name)
            elements.append(
                ParsedElement(
                    element_type="row_group",
                    text=group_text,
                    sheet_name=sheet_name,
                    row_range=(first_row_number, last_row_number),
                )
            )

        return elements

    @staticmethod
    def _detect_header(rows: list[list[str]]) -> tuple[int, list[str]]:
        """
        Find the most likely header row among the first few non-empty rows.

        Heuristic: the first row where the majority of non-empty cells are
        non-numeric text is treated as the header. Falls back to positional
        labels ("Column 1", ...) using row 0 if nothing qualifies.
        """
        search_window = rows[: min(5, len(rows))]
        for idx, row in enumerate(search_window):
            non_empty = [c for c in row if c]
            if not non_empty:
                continue
            numeric_like = sum(1 for c in non_empty if _looks_numeric(c))
            if numeric_like / len(non_empty) < 0.5:
                headers = [c if c else f"Column {i + 1}" for i, c in enumerate(row)]
                return idx, headers

        width = len(rows[0]) if rows else 0
        return -1, [f"Column {i + 1}" for i in range(width)]

    @staticmethod
    def _build_sheet_summary(
        sheet_name: str, headers: list[str], data_rows: list[list[str]]
    ) -> str:
        sample_rows = data_rows[:3]
        sample_lines = []
        for row in sample_rows:
            pairs = ", ".join(
                f"{h}={v}" for h, v in zip(headers, row) if h and v
            )
            if pairs:
                sample_lines.append(pairs)
        sample_block = "\n".join(f"  - {line}" for line in sample_lines)
        return (
            f"Sheet: {sheet_name}\n"
            f"Columns: {', '.join(h for h in headers if h)}\n"
            f"Row count: {len(data_rows)}\n"
            + (f"Sample rows:\n{sample_block}" if sample_block else "")
        )

    @staticmethod
    def _render_row_group(headers: list[str], rows: list[list[str]], sheet_name: str) -> str:
        header_line = f"Sheet: {sheet_name} | Columns: {', '.join(h for h in headers if h)}"
        row_lines = []
        for row in rows:
            pairs = ", ".join(f"{h}={v}" for h, v in zip(headers, row) if h and v)
            if pairs:
                row_lines.append(pairs)
        return header_line + "\n" + "\n".join(row_lines)


def _looks_numeric(value: str) -> bool:
    cleaned = value.replace(",", "").replace("%", "").replace("$", "").strip()
    try:
        float(cleaned)
        return True
    except ValueError:
        return False
