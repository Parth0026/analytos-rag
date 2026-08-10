"""
Structure-aware chunking.

Takes the ordered ``ParsedElement`` list produced by a parser and groups it
into ``Chunk`` objects sized to a token budget, without crossing section
boundaries and without splitting a table row-group mid-row.

Rules of thumb applied here (chosen to target the assignment's failure
modes, particularly #1 "correct document but wrong chunk"):
    - Never merge text from two different sections into one chunk.
    - Never merge text from two different pages/sheets into one chunk
      (page/sheet number must stay a reliable citation anchor).
    - Tables and row-groups are never merged with surrounding prose - they
      get their own chunk(s), rendered as Markdown, with the header row
      repeated in every sub-chunk so a chunk is self-describing alone.
    - A sliding token-window with overlap is used to avoid, e.g., splitting
      a policy's key sentence exactly at a chunk boundary and losing it in
      both halves.
"""

from __future__ import annotations

from src.ingestion.config import IngestionConfig
from src.ingestion.models import Chunk, DocumentMetadata, ParsedElement
from src.ingestion.utils.hashing import make_chunk_id
from src.ingestion.utils.logging_config import get_logger

logger = get_logger(__name__)

try:
    import tiktoken
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "tiktoken is required for token-aware chunking. Install with: pip install tiktoken"
    ) from exc

# Rough fallback ratio (English prose averages ~4 characters/token for
# cl100k-family encodings). Used only if tiktoken's encoding file cannot be
# fetched/cached (e.g. in network-restricted environments), so the pipeline
# degrades gracefully rather than hard-failing on chunking.
_FALLBACK_CHARS_PER_TOKEN = 4


class Chunker:
    """Turns a document's ``ParsedElement`` stream into token-budgeted ``Chunk`` objects."""

    def __init__(self, config: IngestionConfig) -> None:
        self.config = config
        self._encoding = None
        try:
            self._encoding = tiktoken.get_encoding(config.tokenizer_encoding)
        except Exception as exc:  # noqa: BLE001 - e.g. blocked network access to fetch BPE file
            logger.warning(
                "Could not load tiktoken encoding '%s' (%s). Falling back to a "
                "character-based token estimate (~%d chars/token).",
                config.tokenizer_encoding,
                exc,
                _FALLBACK_CHARS_PER_TOKEN,
            )

    def count_tokens(self, text: str) -> int:
        """Estimate token count for a piece of text using the configured encoding."""
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return max(1, len(text) // _FALLBACK_CHARS_PER_TOKEN)

    def chunk_document(
        self, document_id: str, metadata: DocumentMetadata, elements: list[ParsedElement]
    ) -> list[Chunk]:
        """
        Convert a document's elements into final chunks.

        Args:
            document_id: The owning document's ID.
            metadata: Document-level metadata, flattened onto every chunk.
            elements: Ordered elements from the parser.

        Returns:
            List of ``Chunk`` objects in document order.
        """
        chunks: list[Chunk] = []
        base_meta = metadata.to_dict()

        # Group elements into runs that must not be merged across each other:
        # a new run starts whenever section, page_number, or sheet_name changes,
        # or when we hit a table/row_group/sheet_summary element (which forms
        # its own run of exactly one element).
        for run in self._split_into_runs(elements):
            first = run[0]
            if first.element_type == "table":
                chunks.extend(self._chunk_table(run[0], document_id, base_meta, len(chunks)))
            elif first.element_type in ("row_group", "sheet_summary"):
                chunks.extend(self._chunk_atomic(run[0], document_id, base_meta, len(chunks)))
            else:
                chunks.extend(self._chunk_text_run(run, document_id, base_meta, len(chunks)))

        return chunks

    @staticmethod
    def _split_into_runs(elements: list[ParsedElement]) -> list[list[ParsedElement]]:
        """Split elements into contiguous runs safe to window-chunk together."""
        runs: list[list[ParsedElement]] = []
        current: list[ParsedElement] = []

        def _key(el: ParsedElement) -> tuple:
            return (el.section, el.page_number, el.sheet_name)

        for element in elements:
            if element.element_type in ("table", "row_group", "sheet_summary"):
                if current:
                    runs.append(current)
                    current = []
                runs.append([element])
                continue

            if current and _key(current[-1]) != _key(element):
                runs.append(current)
                current = []
            current.append(element)

        if current:
            runs.append(current)
        return runs

    def _chunk_text_run(
        self,
        run: list[ParsedElement],
        document_id: str,
        base_meta: dict,
        start_index: int,
    ) -> list[Chunk]:
        """Sliding token-window chunking over a run of same-section paragraphs/headings."""
        chunk_size = self.config.chunk_size_tokens
        overlap = self.config.chunk_overlap_tokens

        # Work at the sentence/line granularity we already have (one ParsedElement per line).
        pieces = [el.text for el in run if el.text]
        if not pieces:
            return []

        token_counts = [self.count_tokens(p) for p in pieces]
        chunks: list[Chunk] = []
        i = 0
        chunk_index = start_index
        while i < len(pieces):
            window_texts: list[str] = []
            window_tokens = 0
            j = i
            while j < len(pieces) and window_tokens + token_counts[j] <= chunk_size:
                window_texts.append(pieces[j])
                window_tokens += token_counts[j]
                j += 1

            if not window_texts:
                # A single piece exceeds chunk_size on its own; take it anyway (unsplit)
                # rather than producing an empty chunk.
                window_texts = [pieces[i]]
                window_tokens = token_counts[i]
                j = i + 1

            content = "\n".join(window_texts)
            chunk_meta = dict(base_meta)
            chunk_meta.update(
                {
                    "section": run[0].section,
                    "page_number": run[0].page_number,
                    "sheet_name": run[0].sheet_name,
                    "chunk_strategy": "sliding_token_window",
                }
            )
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(document_id, chunk_index, content),
                    document_id=document_id,
                    content=content,
                    content_type="text",
                    chunk_index=chunk_index,
                    token_count=window_tokens,
                    metadata=chunk_meta,
                )
            )
            chunk_index += 1

            if j >= len(pieces):
                break

            # Step back by `overlap` tokens worth of pieces for the next window's start.
            back_tokens = 0
            k = j - 1
            while k > i and back_tokens < overlap:
                back_tokens += token_counts[k]
                k -= 1
            i = max(k, i + 1)  # guarantee forward progress

        return chunks

    def _chunk_table(
        self, element: ParsedElement, document_id: str, base_meta: dict, start_index: int
    ) -> list[Chunk]:
        """Render a table element to Markdown and split it if it exceeds the table token budget."""
        if not element.table_data:
            return []

        header, *body_rows = element.table_data
        max_tokens = self.config.max_table_tokens
        chunks: list[Chunk] = []
        chunk_index = start_index

        row_batches: list[list[list[str]]] = []
        current_batch: list[list[str]] = []
        current_tokens = self.count_tokens(_render_markdown_table([header]))
        for row in body_rows:
            row_md = _render_markdown_row(row)
            row_tokens = self.count_tokens(row_md)
            if current_batch and current_tokens + row_tokens > max_tokens:
                row_batches.append(current_batch)
                current_batch = []
                current_tokens = self.count_tokens(_render_markdown_table([header]))
            current_batch.append(row)
            current_tokens += row_tokens
        if current_batch:
            row_batches.append(current_batch)
        if not row_batches:
            row_batches = [[]]

        for batch in row_batches:
            content = _render_markdown_table([header] + batch)
            chunk_meta = dict(base_meta)
            chunk_meta.update(
                {
                    "section": element.section,
                    "page_number": element.page_number,
                    "sheet_name": element.sheet_name,
                    "chunk_strategy": "table_row_batch",
                }
            )
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(document_id, chunk_index, content),
                    document_id=document_id,
                    content=content,
                    content_type="table",
                    chunk_index=chunk_index,
                    token_count=self.count_tokens(content),
                    metadata=chunk_meta,
                )
            )
            chunk_index += 1

        return chunks

    def _chunk_atomic(
        self, element: ParsedElement, document_id: str, base_meta: dict, start_index: int
    ) -> list[Chunk]:
        """
        Wrap a single pre-shaped element (Excel row-group or sheet-summary) into one chunk.

        These are already sized by the XLSX parser's `max_rows_per_chunk`, but
        we still respect the token budget defensively: an oversized group is
        split evenly by line count rather than dropped.
        """
        content_type = "sheet_summary" if element.element_type == "sheet_summary" else "table_row_group"
        tokens = self.count_tokens(element.text)
        base_chunk_meta = dict(base_meta)
        base_chunk_meta.update(
            {
                "section": element.section,
                "page_number": element.page_number,
                "sheet_name": element.sheet_name,
                "row_range": list(element.row_range) if element.row_range else None,
                "chunk_strategy": "atomic_row_group",
            }
        )

        if tokens <= self.config.chunk_size_tokens or element.element_type == "sheet_summary":
            return [
                Chunk(
                    chunk_id=make_chunk_id(document_id, start_index, element.text),
                    document_id=document_id,
                    content=element.text,
                    content_type=content_type,
                    chunk_index=start_index,
                    token_count=tokens,
                    metadata=base_chunk_meta,
                )
            ]

        # Oversized row-group: split its lines roughly in half (header line repeated).
        lines = element.text.split("\n")
        header_line, data_lines = lines[0], lines[1:]
        mid = max(1, len(data_lines) // 2)
        halves = [data_lines[:mid], data_lines[mid:]]
        chunks = []
        for offset, half in enumerate(halves):
            if not half:
                continue
            content = header_line + "\n" + "\n".join(half)
            chunk_meta = dict(base_chunk_meta)
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(document_id, start_index + offset, content),
                    document_id=document_id,
                    content=content,
                    content_type=content_type,
                    chunk_index=start_index + offset,
                    token_count=self.count_tokens(content),
                    metadata=chunk_meta,
                )
            )
        return chunks


def _render_markdown_row(row: list[str]) -> str:
    return "| " + " | ".join(cell.replace("|", "/") for cell in row) + " |"


def _render_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header, *body = rows
    lines = [_render_markdown_row(header), _render_markdown_row(["---"] * len(header))]
    lines.extend(_render_markdown_row(r) for r in body)
    return "\n".join(lines)
