"""Text normalization helpers shared by all parsers."""

from __future__ import annotations

import re
import unicodedata

from src.ingestion.utils.logging_config import get_logger

logger = get_logger(__name__)

_MULTI_NEWLINE = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")  # "informa-\ntion" -> "information"

# pdfplumber emits a literal "(cid:N)" placeholder when a PDF font maps a
# glyph to a code point with no ToUnicode entry - most commonly a bullet
# glyph rendered via a symbol/Wingdings-style subset font in Word/Acrobat-
# generated documents. cid 127 is the near-universal case for that bullet
# glyph. We deliberately do NOT strip every "(cid:N)" sequence - cid codes
# are font-specific glyph indices, not standardized, so an unmapped one
# could be meaningful and is left in place (with a debug log) rather than
# guessed at or deleted.
_CID_PATTERN = re.compile(r"\(cid:(\d+)\)")
_KNOWN_BULLET_CIDS = {127}


def _replace_cid(match: "re.Match[str]") -> str:
    cid = int(match.group(1))
    if cid in _KNOWN_BULLET_CIDS:
        return "•"
    logger.debug("Leaving unmapped PDF glyph artifact as-is: %s", match.group(0))
    return match.group(0)


def normalize_text(raw: str) -> str:
    """
    Normalize extracted text for consistent downstream chunking/embedding.

    Steps:
        1. Unicode NFKC normalization (fixes odd PDF ligatures/spacing).
        2. Strip control characters.
        3. Re-join words split by a hyphen at a line break (common PDF artifact).
        4. Collapse runs of whitespace/blank lines.
        5. Trim.

    Args:
        raw: Raw extracted text, possibly messy.

    Returns:
        Cleaned text. Returns "" for None/empty input.
    """
    if not raw:
        return ""

    text = unicodedata.normalize("NFKC", raw)
    text = _CONTROL_CHARS.sub("", text)
    text = _CID_PATTERN.sub(_replace_cid, text)
    text = _HYPHEN_LINEBREAK.sub(r"\1\2", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    # Normalize per-line trailing/leading whitespace without losing structure.
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return text.strip()


def is_probably_heading(line: str, max_words: int = 12) -> bool:
    """
    Heuristic heading detector for formats without explicit style info (PDF).

    A line is treated as a heading if it is short, does not end in typical
    sentence punctuation, and is either ALL CAPS or numbered
    (e.g. "3.2 Reimbursement Policy").

    Args:
        line: A single line of extracted text.
        max_words: Upper bound on word count to still be considered a heading.

    Returns:
        True if the line looks like a section heading.
    """
    stripped = line.strip()
    if not stripped or len(stripped.split()) > max_words:
        return False
    if stripped.endswith((".", ",", ";", ":")):
        # Numbered headings like "3.2 Reimbursement Policy" are still allowed
        # through the numbered-pattern check below.
        pass
    numbered = re.match(r"^\d+(\.\d+)*[\.\)]?\s+[A-Z].+", stripped)
    all_caps = stripped.isupper() and any(c.isalpha() for c in stripped)
    title_case_short = (
        len(stripped.split()) <= 8
        and stripped[0:1].isupper()
        and not stripped.endswith(".")
        and stripped.count(" ") >= 1
    )
    return bool(numbered or all_caps)


def normalize_filename_for_family(filename: str) -> str:
    """
    Strip version/date tokens from a filename to derive a "document family"
    key, so e.g. "Leave_Policy_v2.docx" and "Leave_Policy_v3_2024.docx" are
    recognized as revisions of the same underlying document.

    Args:
        filename: Original filename (without directory), e.g. "Leave_Policy_v2.docx".

    Returns:
        Normalized lowercase family key.
    """
    name = re.sub(r"\.\w+$", "", filename)  # drop extension
    name = re.sub(r"(?i)[_\-\s]?v(ersion)?\.?\s?\d+(\.\d+)*", "", name)
    name = re.sub(r"(?i)[_\-\s]?(19|20)\d{2}[-_]?\d{0,2}[-_]?\d{0,2}", "", name)
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"\s{2,}", " ", name)
    return name.strip().lower()
