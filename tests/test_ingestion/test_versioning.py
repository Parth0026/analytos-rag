from datetime import date

from src.ingestion.metadata.versioning import (
    VersionResolver,
    extract_effective_date,
    extract_version,
)
from src.ingestion.models import DocumentMetadata


def test_extract_version_from_filename():
    assert extract_version("Leave_Policy_v2.1.docx") == "2.1"


def test_extract_version_from_body_text():
    assert extract_version("This is Version 3 of the expense policy.") == "3"


def test_extract_version_returns_none_when_absent():
    assert extract_version("Expense Reimbursement Policy.docx") is None


def test_extract_effective_date_from_label():
    text = "Effective Date: 2024-01-15\nThis policy applies to all employees."
    assert extract_effective_date(text) == date(2024, 1, 15)


def test_extract_effective_date_ignores_unlabeled_dates():
    text = "Contact us at extension 2024 or visit us on 2023-05-01 for lunch."
    # No "Effective"/"Updated"/"Revised" label present -> should not guess.
    assert extract_effective_date(text) is None


def _doc(name: str, effective_date=None, version=None) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=f"doc_{name}",
        document_name=name,
        document_type="docx",
        source=f"data/HR/{name}",
        department="HR",
        version=version,
        effective_date=effective_date,
    )


def test_version_resolver_prefers_effective_date():
    docs = [
        _doc("Leave_Policy_2023.docx", effective_date=date(2023, 1, 1)),
        _doc("Leave_Policy_2024.docx", effective_date=date(2024, 1, 1)),
    ]
    VersionResolver().resolve(docs)
    assert docs[0].is_current is False
    assert docs[1].is_current is True


def test_version_resolver_falls_back_to_version_number():
    docs = [
        _doc("Expense_Policy_v1.docx", version="1"),
        _doc("Expense_Policy_v2.docx", version="2"),
    ]
    VersionResolver().resolve(docs)
    assert docs[0].is_current is False
    assert docs[1].is_current is True


def test_version_resolver_leaves_unknown_when_no_signal():
    # Same family (same normalized name/department), but neither document
    # carries a version or effective_date signal -> currency is left unknown
    # rather than guessed.
    docs = [_doc("IT_Security_Policy.docx"), _doc("IT_Security_Policy.docx")]
    VersionResolver().resolve(docs)
    assert docs[0].is_current is None
    assert docs[1].is_current is None


def test_version_resolver_ignores_single_document_families():
    docs = [_doc("Unique_Policy.docx")]
    VersionResolver().resolve(docs)
    assert docs[0].is_current is None
