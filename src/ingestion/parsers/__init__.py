"""File-type parsers. Each parser turns one source file into a ParsedDocument."""

from src.ingestion.parsers.base import BaseParser
from src.ingestion.parsers.docx_parser import DocxParser
from src.ingestion.parsers.pdf_parser import PdfParser
from src.ingestion.parsers.xlsx_parser import XlsxParser

__all__ = ["BaseParser", "DocxParser", "PdfParser", "XlsxParser"]
