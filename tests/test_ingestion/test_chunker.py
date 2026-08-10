from src.ingestion.chunker import Chunker
from src.ingestion.config import IngestionConfig
from src.ingestion.models import DocumentMetadata, ParsedElement


def _metadata() -> DocumentMetadata:
    return DocumentMetadata(
        document_id="doc_test123",
        document_name="Test_Policy.pdf",
        document_type="pdf",
        source="data/HR/Test_Policy.pdf",
        department="HR",
    )


def test_chunker_keeps_different_sections_separate():
    config = IngestionConfig(chunk_size_tokens=400, chunk_overlap_tokens=0)
    chunker = Chunker(config)
    elements = [
        ParsedElement(element_type="heading", text="Leave Policy", section="Leave Policy", page_number=1),
        ParsedElement(element_type="paragraph", text="Employees get 20 days.", section="Leave Policy", page_number=1),
        ParsedElement(element_type="heading", text="Expense Policy", section="Expense Policy", page_number=2),
        ParsedElement(element_type="paragraph", text="Submit receipts within 30 days.", section="Expense Policy", page_number=2),
    ]
    chunks = chunker.chunk_document("doc_test123", _metadata(), elements)

    sections_seen = {c.metadata["section"] for c in chunks}
    assert "Leave Policy" in sections_seen
    assert "Expense Policy" in sections_seen
    # No chunk should mix content from both sections.
    for chunk in chunks:
        if chunk.metadata["section"] == "Leave Policy":
            assert "receipts" not in chunk.content
        if chunk.metadata["section"] == "Expense Policy":
            assert "20 days" not in chunk.content


def test_chunker_respects_token_budget():
    config = IngestionConfig(chunk_size_tokens=15, chunk_overlap_tokens=2)
    chunker = Chunker(config)
    long_paragraphs = [
        ParsedElement(
            element_type="paragraph",
            text=f"This is sentence number {i} in a long HR policy document about leave.",
            section="Leave Policy",
            page_number=1,
        )
        for i in range(10)
    ]
    chunks = chunker.chunk_document("doc_test123", _metadata(), long_paragraphs)

    assert len(chunks) > 1
    for chunk in chunks:
        # Allow slight overshoot only when a single piece alone exceeds the budget.
        assert chunk.token_count <= config.chunk_size_tokens + 25


def test_chunker_produces_markdown_table_chunk():
    config = IngestionConfig()
    chunker = Chunker(config)
    table_element = ParsedElement(
        element_type="table",
        text="",
        section="Salary Bands",
        page_number=3,
        table_data=[["Band", "Min", "Max"], ["L1", "50000", "70000"], ["L2", "70000", "95000"]],
    )
    chunks = chunker.chunk_document("doc_test123", _metadata(), [table_element])

    assert len(chunks) == 1
    assert chunks[0].content_type == "table"
    assert "Band" in chunks[0].content
    assert "L1" in chunks[0].content


def test_chunker_wraps_row_group_as_atomic_chunk():
    config = IngestionConfig()
    chunker = Chunker(config)
    row_group = ParsedElement(
        element_type="row_group",
        text="Sheet: Payroll | Columns: Name, Salary\nName=Alice, Salary=90000",
        sheet_name="Payroll",
        row_range=(2, 2),
    )
    chunks = chunker.chunk_document("doc_test123", _metadata(), [row_group])

    assert len(chunks) == 1
    assert chunks[0].content_type == "table_row_group"
    assert chunks[0].metadata["sheet_name"] == "Payroll"
    assert chunks[0].metadata["row_range"] == [2, 2]
