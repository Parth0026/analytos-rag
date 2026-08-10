"""
Version and effective-date extraction, plus cross-document "is_current"
resolution.

This module exists specifically to help the RAG system later handle the
"conflicting information / newer vs older documents" evaluation scenario:
if two documents describe the same policy but one is stale, retrieval-time
filtering/boosting needs a reliable `is_current` signal, and that signal
can only be computed by comparing documents *within the same family*, which
requires a second pass after all documents have been parsed.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Optional

from dateutil import parser as dateutil_parser

from src.ingestion.models import DocumentMetadata
from src.ingestion.utils.logging_config import get_logger
from src.ingestion.utils.text_utils import normalize_filename_for_family

logger = get_logger(__name__)

# "v2", "v2.1", "Version 3", "Ver. 1.0", "Leave_Policy_v2.1.docx"
# Boundary is (start | underscore | hyphen | space | dot) rather than \b, since
# \b does not fire between "_" and "v" (both are word characters).
_VERSION_PATTERN = re.compile(r"(?i)(?:^|[_\-\s.])v(?:er(?:sion)?)?\.?\s?(\d+(?:\.\d+){0,2})\b")

# "Effective Date: 2024-01-15", "Effective: Jan 15, 2024", "Effective from 15/01/2024"
_EFFECTIVE_DATE_PATTERN = re.compile(
    r"(?i)effective\s*(?:date)?\s*[:\-]?\s*(?:from|as of)?\s*"
    r"([A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})"
)

# Generic fallback: "Last Updated: <date>", "Revised: <date>"
_UPDATED_DATE_PATTERN = re.compile(
    r"(?i)(?:last\s+updated|revised|updated\s+on)\s*[:\-]?\s*"
    r"([A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})"
)


def extract_version(text: str) -> Optional[str]:
    """
    Extract a version string (e.g. "2.1") from filename or document text.

    Args:
        text: Filename or a slice of document body text (e.g. first page/paragraphs).

    Returns:
        Version string like "2.1", or None if not confidently found.
    """
    match = _VERSION_PATTERN.search(text)
    return match.group(1) if match else None


def extract_effective_date(text: str) -> Optional[date]:
    """
    Extract an effective/updated date from document text using explicit
    "Effective Date:" / "Last Updated:" style labels only.

    We deliberately do NOT try to parse arbitrary dates found anywhere in
    the text (too many false positives - phone numbers, page numbers,
    unrelated dates mentioned in body text). Only labeled dates are trusted.

    Args:
        text: A slice of document text, ideally the first ~2000 characters
            where such headers/footers typically live.

    Returns:
        A ``date`` object, or None if no labeled date is confidently found.
    """
    for pattern in (_EFFECTIVE_DATE_PATTERN, _UPDATED_DATE_PATTERN):
        match = pattern.search(text)
        if not match:
            continue
        raw_date = match.group(1)
        try:
            return dateutil_parser.parse(raw_date, fuzzy=False).date()
        except (ValueError, OverflowError):
            logger.debug("Could not parse candidate date string: %r", raw_date)
            continue
    return None


class VersionResolver:
    """
    Groups documents into "families" (same underlying document, different
    revisions) and marks the most current one.

    Resolution priority, most to least reliable:
        1. Explicit `effective_date` (latest wins).
        2. Explicit `version` number (highest wins), if no dates available.
        3. Unknown: `is_current` left as None (we do not guess).
    """

    def resolve(self, documents: list[DocumentMetadata]) -> None:
        """
        Mutates each ``DocumentMetadata.is_current`` in place.

        Args:
            documents: All parsed documents' metadata across the corpus.
        """
        families: dict[str, list[DocumentMetadata]] = {}
        for doc in documents:
            family_key = f"{doc.department}::{normalize_filename_for_family(doc.document_name)}"
            families.setdefault(family_key, []).append(doc)

        for family_key, docs in families.items():
            if len(docs) == 1:
                # Nothing to compare against; leave as-is (None unless a
                # parser explicitly set it, which it doesn't today).
                continue

            dated = [d for d in docs if d.effective_date is not None]
            if dated:
                latest = max(dated, key=lambda d: d.effective_date)
                for d in docs:
                    d.is_current = d is latest or d.effective_date == latest.effective_date
                logger.info(
                    "Resolved currency for family '%s' via effective_date (%d docs).",
                    family_key,
                    len(docs),
                )
                continue

            versioned = [d for d in docs if d.version is not None]
            if versioned:
                def _version_key(d: DocumentMetadata) -> tuple[int, ...]:
                    return tuple(int(p) for p in d.version.split("."))

                latest = max(versioned, key=_version_key)
                for d in docs:
                    d.is_current = d is latest or (
                        d.version is not None and _version_key(d) == _version_key(latest)
                    )
                logger.info(
                    "Resolved currency for family '%s' via version number (%d docs).",
                    family_key,
                    len(docs),
                )
                continue

            logger.warning(
                "Family '%s' has %d documents but no version/date signal - "
                "is_current left unknown for all of them.",
                family_key,
                len(docs),
            )
