from datetime import date
from pathlib import Path

from src.ingestion.config import IngestionConfig
from src.ingestion.pipeline import IngestionPipeline


def test_pipeline_discovers_all_supported_files(knowledge_base: Path):
    pipeline = IngestionPipeline(IngestionConfig())
    files = pipeline.discover_files(knowledge_base)
    suffixes = {f.suffix.lower() for f in files}
    assert suffixes == {".docx", ".xlsx", ".pdf"}
    assert len(files) == 7


def test_pipeline_end_to_end_produces_chunks(knowledge_base: Path):
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    assert len(result.chunks) > 0
    assert len(result.documents) == 7
    assert not result.failed_documents

    for chunk in result.chunks:
        assert chunk.metadata["document_id"]
        assert chunk.metadata["document_name"]
        assert chunk.metadata["department"] in ("HR", "Finance", "Sales")


def test_pipeline_resolves_currency_across_versions(knowledge_base: Path):
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    leave_docs = [d for d in result.documents if "Leave_Policy" in d.document_name]
    assert len(leave_docs) == 2

    v1 = next(d for d in leave_docs if "v1" in d.document_name)
    v2 = next(d for d in leave_docs if "v2" in d.document_name)
    assert v1.is_current is False
    assert v2.is_current is True
    assert v1.effective_date is not None
    assert v2.effective_date is not None
    assert v2.effective_date > v1.effective_date


def test_pipeline_preserves_excel_row_and_column_context(knowledge_base: Path):
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    row_chunks = [c for c in result.chunks if c.content_type == "table_row_group"]
    assert row_chunks, "Expected at least one Excel row-group chunk"
    combined = "\n".join(c.content for c in row_chunks)
    assert "Sheet: Budget" in combined
    assert "Department=" in combined
    assert "Allocated=" in combined

    summary_chunks = [c for c in result.chunks if c.content_type == "sheet_summary"]
    assert summary_chunks
    assert "Budget" in summary_chunks[0].content


def test_pipeline_extracts_docx_table_as_separate_chunk(knowledge_base: Path):
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    docx_table_chunks = [
        c
        for c in result.chunks
        if c.content_type == "table" and c.metadata["document_type"] == "docx"
    ]
    assert docx_table_chunks
    assert any("Annual" in c.content for c in docx_table_chunks)


def test_pipeline_parses_pdf_text_and_sections(knowledge_base: Path):
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    pdf_chunks = [c for c in result.chunks if c.metadata["document_type"] == "pdf"]
    assert pdf_chunks
    assert any("thirty days" in c.content for c in pdf_chunks)
    assert any(c.metadata["page_number"] == 1 for c in pdf_chunks)


def test_pdf_metadata_extracted_from_non_final_header_line(knowledge_base: Path):
    """Regression: version/effective-date info in the middle of PDF page 1
    must not be dropped just because it isn't the last line pdfplumber
    emitted for that page."""
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    doc = next(d for d in result.documents if d.document_name == "Reimbursement_Policy.pdf")
    assert doc.version == "5.1"
    assert doc.effective_date == date(2026, 2, 1)


def test_pdf_short_table_values_do_not_corrupt_surrounding_prose(knowledge_base: Path):
    """Regression: short cell values that are substrings of unrelated numbers
    on the page (e.g. "5" inside "99.5%", "100" inside "100k") must not be
    stripped from prose via naive text matching, and headings/prose outside
    the table must survive intact."""
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    doc_chunks = [
        c for c in result.chunks if c.metadata["document_name"] == "Pricing_Comparison.pdf"
    ]

    table_chunks = [c for c in doc_chunks if c.content_type == "table"]
    assert table_chunks
    assert any("99.5%" in c.content for c in table_chunks)

    text_chunks = [c for c in doc_chunks if c.content_type == "text"]
    combined_text = "\n".join(c.content for c in text_chunks)
    assert "2. Subscription tiers" in combined_text
    assert "100k calls/mo" in combined_text
    # A corrupted extraction would drop the "5" from "99.5%" (since "5" is
    # also a standalone table cell value) - confirm it survives intact.
    assert "99.5%" in combined_text
    assert "99.%" not in combined_text


def test_pdf_table_content_not_duplicated_as_prose(knowledge_base: Path):
    """Regression: short table cell values (prices, counts) must be removed
    from the raw-text pass, not just long ones, so they don't also appear
    as malformed paragraph chunks alongside the structured table chunk."""
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(knowledge_base)

    pricing_chunks = [
        c for c in result.chunks if c.metadata["document_name"] == "Pricing_Guide.pdf"
    ]

    table_chunks = [c for c in pricing_chunks if c.content_type == "table"]
    assert table_chunks
    assert any("$29" in c.content for c in table_chunks)

    text_chunks = [c for c in pricing_chunks if c.content_type == "text"]
    assert any("subscription tiers" in c.content for c in text_chunks)
    assert not any("$29" in c.content for c in text_chunks)
    assert not any("Starter" in c.content for c in text_chunks)


def test_document_ids_are_stable_across_reruns(knowledge_base: Path):
    pipeline = IngestionPipeline(IngestionConfig())
    result_1 = pipeline.run(knowledge_base)
    result_2 = pipeline.run(knowledge_base)

    ids_1 = sorted(d.document_id for d in result_1.documents)
    ids_2 = sorted(d.document_id for d in result_2.documents)
    assert ids_1 == ids_2


def test_pdf_table_receives_section_of_nearest_preceding_heading_not_last_page_heading(
    approval_matrix_pdf: Path,
):
    """Regression: a table must be associated with the heading immediately
    above it on the page, not whichever heading is last on the page."""
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(approval_matrix_pdf.parent)

    table_chunks = [
        c
        for c in result.chunks
        if c.content_type == "table" and "Direct Manager" in c.content
    ]
    assert table_chunks, "Expected the approval matrix table to be extracted as a table chunk"

    for chunk in table_chunks:
        assert chunk.metadata["section"] == "7. Approval Matrix"
        assert chunk.metadata["section"] != "9. Contact"


def test_pdf_headings_after_table_still_get_their_own_correct_sections(
    approval_matrix_pdf: Path,
):
    """Regression guard: the fix must not disturb normal heading tracking -
    headings AFTER the table must still receive their own text as section."""
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(approval_matrix_pdf.parent)

    contact_heading_chunks = [
        c
        for c in result.chunks
        if c.content_type == "text" and "9. Contact" in c.content
    ]
    assert contact_heading_chunks, "Expected a text chunk containing the '9. Contact' heading"
    assert any(c.metadata["section"] == "9. Contact" for c in contact_heading_chunks)


def test_pdf_body_paragraph_before_table_keeps_its_section(approval_matrix_pdf: Path):
    """The prose paragraph between the heading and the table must keep the
    section of the heading immediately above IT too (unchanged behavior)."""
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(approval_matrix_pdf.parent)

    body_chunks = [
        c
        for c in result.chunks
        if c.content_type == "text" and "required approver" in c.content.lower()
    ]
    assert body_chunks, "Expected the intro paragraph to be extracted as a text chunk"
    assert all(c.metadata["section"] == "7. Approval Matrix" for c in body_chunks)


def test_pdf_table_last_on_page_keeps_correct_section(trailing_table_pdf: Path):
    """Regression guard: a table that is already the last element on its
    page (no heading follows it) must be unaffected by the fix."""
    pipeline = IngestionPipeline(IngestionConfig())
    result = pipeline.run(trailing_table_pdf.parent)

    table_chunks = [c for c in result.chunks if c.content_type == "table"]
    assert table_chunks, "Expected the non-reimbursable items table to be extracted"
    assert any(c.metadata["section"] == "6. Non-Reimbursable Expenses" for c in table_chunks)
