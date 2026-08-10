from src.ingestion.utils.text_utils import (
    is_probably_heading,
    normalize_filename_for_family,
    normalize_text,
)


def test_normalize_text_collapses_whitespace_and_blank_lines():
    raw = "Line one\n\n\n\nLine   two   with   spaces"
    result = normalize_text(raw)
    assert "\n\n\n" not in result
    assert "   " not in result


def test_normalize_text_rejoins_hyphenated_linebreaks():
    raw = "This is a reimbursa-\ntion policy."
    result = normalize_text(raw)
    assert "reimbursation" in result


def test_normalize_text_handles_empty_input():
    assert normalize_text("") == ""
    assert normalize_text(None) == ""  # type: ignore[arg-type]


def test_is_probably_heading_detects_numbered_heading():
    assert is_probably_heading("3.2 Reimbursement Policy")


def test_is_probably_heading_detects_all_caps():
    assert is_probably_heading("LEAVE POLICY OVERVIEW")


def test_is_probably_heading_rejects_long_sentence():
    sentence = "Employees must submit their reimbursement forms within thirty days of purchase."
    assert not is_probably_heading(sentence)


def test_normalize_text_converts_known_bullet_cid():
    raw = "(cid:127) Expenses must be reasonable, necessary, and directly related to business."
    result = normalize_text(raw)
    assert "(cid:127)" not in result
    assert result.startswith("•")


def test_normalize_text_leaves_unmapped_cid_untouched():
    raw = "See footnote (cid:9999) for details."
    result = normalize_text(raw)
    assert "(cid:9999)" in result


def test_normalize_filename_for_family_strips_version_and_date():
    assert normalize_filename_for_family("Leave_Policy_v2.docx") == "leave policy"
    assert normalize_filename_for_family("Leave_Policy_v3_2024.docx") == "leave policy"
    assert normalize_filename_for_family("Leave_Policy.docx") == "leave policy"
