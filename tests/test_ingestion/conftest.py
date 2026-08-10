"""
Fixtures that generate small, synthetic PDF/DOCX/XLSX files on disk so the
ingestion pipeline can be tested end-to-end without depending on the real
(assignment-provided) knowledge base.
"""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest
from docx import Document
from fpdf import FPDF


@pytest.fixture
def knowledge_base(tmp_path: Path) -> Path:
    """
    Build a tiny synthetic knowledge base with one doc per department/type,
    plus a two-version "family" (old vs new leave policy) to exercise
    VersionResolver, and a table-bearing DOCX.
    """
    root = tmp_path / "kb"
    (root / "HR").mkdir(parents=True)
    (root / "Finance").mkdir(parents=True)
    (root / "Sales").mkdir(parents=True)

    _make_docx(
        root / "HR" / "Leave_Policy_v1.docx",
        title="Leave Policy",
        body_paragraphs=["Effective Date: 2022-01-01", "Employees get 15 days of annual leave."],
        table_rows=[["Leave Type", "Days"], ["Annual", "15"], ["Sick", "10"]],
    )
    _make_docx(
        root / "HR" / "Leave_Policy_v2.docx",
        title="Leave Policy",
        body_paragraphs=["Effective Date: 2024-06-01", "Employees get 20 days of annual leave."],
        table_rows=[["Leave Type", "Days"], ["Annual", "20"], ["Sick", "10"]],
    )
    _make_xlsx(
        root / "Finance" / "Q1_Budget.xlsx",
        sheet_name="Budget",
        headers=["Department", "Allocated", "Spent"],
        rows=[["HR", 100000, 82000], ["IT", 250000, 244000], ["Sales", 300000, 310000]],
    )
    _make_pdf(
        root / "Finance" / "Expense_Policy.pdf",
        lines=[
            "EXPENSE POLICY",
            "Effective Date: 2023-03-01",
            "All employees must submit receipts within thirty days of purchase.",
            "REIMBURSEMENT LIMITS",
            "Meals are capped at fifty dollars per day while traveling for business.",
        ],
    )
    _make_pdf(
        root / "Finance" / "Reimbursement_Policy.pdf",
        lines=[
            "REIMBURSEMENT POLICY",
            "Northwind Traders, Inc. | Finance Department",
            "Effective: February 1, 2026 | Version 5.1",
            "Expenses must be reasonable, necessary, and directly related to business.",
            "Submit all receipts within thirty days of purchase.",
        ],
    )
    _make_pdf_with_table(
        root / "Sales" / "Pricing_Guide.pdf",
        intro_lines=["PRICING GUIDE", "See the subscription tiers below."],
        table_rows=[["Tier", "Price", "Seats"], ["Starter", "$29", "5"], ["Pro", "$59", "10"]],
    )
    _make_pdf_with_table(
        root / "Sales" / "Pricing_Comparison.pdf",
        intro_lines=[
            "2. Subscription tiers",
            "Uptime guarantee is 99.5% across all tiers, with support for 100k calls/mo.",
        ],
        table_rows=[["Tier", "Uptime", "Calls"], ["Starter", "99.5%", "100k"], ["Pro", "99.5%", "500k"]],
    )

    return root


def _make_pdf(path: Path, lines: list[str]) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    for line in lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 10, line, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def _make_pdf_with_table(path: Path, intro_lines: list[str], table_rows: list[list[str]]) -> None:
    """Build a PDF with prose followed by a bordered (pdfplumber-detectable) table,
    to exercise the raw-text/table de-duplication logic."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    for line in intro_lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 10, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    col_width = 40
    for row in table_rows:
        for value in row:
            pdf.cell(col_width, 8, value, border=1)
        pdf.ln(8)
    pdf.output(str(path))


def _make_docx(
    path: Path, title: str, body_paragraphs: list[str], table_rows: list[list[str]] | None = None
) -> None:
    doc = Document()
    doc.add_heading(title, level=1)
    for para in body_paragraphs:
        doc.add_paragraph(para)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r, row in enumerate(table_rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    doc.save(str(path))


def _make_xlsx(path: Path, sheet_name: str, headers: list[str], rows: list[list]) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = sheet_name
    sheet.append(headers)
    for row in rows:
        sheet.append(row)
    workbook.save(str(path))



def _make_pdf_heading_table_trailing(
    path: Path,
    heading_before: str,
    body_paragraph: str,
    table_rows: list[list[str]],
    trailing_headings: list[str],
) -> None:
    """Build a PDF reproducing the real bug shape: a heading, a body
    paragraph, a bordered table, then one or more further headings on the
    SAME page after the table."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)

    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 10, heading_before, new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 10, body_paragraph, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    col_width = 55
    for row in table_rows:
        for value in row:
            pdf.cell(col_width, 8, value, border=1)
        pdf.ln(8)
    pdf.ln(4)

    for heading in trailing_headings:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")

    pdf.output(str(path))


@pytest.fixture
def approval_matrix_pdf(tmp_path: Path) -> Path:
    """
    Isolated single-PDF fixture reproducing the real ExpensePolicy.pdf bug
    shape:

        7. Approval Matrix
        <body paragraph>
        [approval table]
        8. Reimbursement Timeline
        9. Contact

    The approval table must be associated with "7. Approval Matrix" (the
    heading immediately above it), not "9. Contact" (the last heading on
    the page). Deliberately built in its own tmp_path directory, separate
    from `knowledge_base`, so it cannot affect the file/document counts
    asserted by the existing integration tests.
    """
    root = tmp_path / "kb_approval_matrix"
    root.mkdir(parents=True)
    path = root / "ExpensePolicy.pdf"
    _make_pdf_heading_table_trailing(
        path,
        heading_before="7. Approval Matrix",
        body_paragraph="The table below lists the required approver for each expense amount.",
        table_rows=[
            ["Expense Amount", "Required Approver"],
            ["Up to $500", "Direct Manager"],
            ["Above $10000", "VP and Finance Business Partner"],
        ],
        trailing_headings=["8. Reimbursement Timeline", "9. Contact"],
    )
    return path


@pytest.fixture
def trailing_table_pdf(tmp_path: Path) -> Path:
    """
    Isolated single-PDF fixture where the table is the LAST element on its
    page (no heading follows it) - the already-correct case, reusing the
    existing, unmodified `_make_pdf_with_table` helper. Also in its own
    tmp_path directory, independent of `knowledge_base`.
    """
    root = tmp_path / "kb_trailing_table"
    root.mkdir(parents=True)
    path = root / "TrailingTable.pdf"
    _make_pdf_with_table(
        path,
        intro_lines=["6. Non-Reimbursable Expenses", "The following items are not reimbursable."],
        table_rows=[["Item", "Reimbursable"], ["Alcohol", "No"], ["Parking", "Yes"]],
    )
    return path

