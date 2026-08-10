"""Infer a document's owning department from its location in the knowledge base."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def infer_department(path: Path, known_departments: tuple[str, ...]) -> Optional[str]:
    """
    Infer department by checking whether any path component matches a known
    department name (case-insensitive).

    Example:
        data/HR/Policies/Leave_Policy.pdf -> "HR"

    Args:
        path: Full path to the source file.
        known_departments: Canonical department names to match against,
            e.g. ("HR", "Finance", "IT", "Sales", "Legal").

    Returns:
        The canonical department name if found, else None. We deliberately
        return None rather than guessing, since a wrong department label
        would silently corrupt filtered retrieval later.
    """
    lookup = {dept.lower(): dept for dept in known_departments}
    for part in path.parts:
        if part.lower() in lookup:
            return lookup[part.lower()]
    return None
