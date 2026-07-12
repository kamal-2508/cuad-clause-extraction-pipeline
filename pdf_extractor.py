"""
Extracts raw text from CUAD contract PDFs.

Uses pdfplumber as the primary extractor (better layout handling for
contracts with tables/columns) and falls back to PyPDF2 if a PDF fails
to parse (some CUAD PDFs are scans or have unusual encodings).
"""

import logging

import pdfplumber
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)


def extract_text_pdfplumber(pdf_path: str) -> str:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return "\n".join(pages)


def extract_text_pypdf2(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def extract_text(pdf_path: str) -> str:
    """Extract text from a single PDF, trying pdfplumber then PyPDF2."""
    try:
        text = extract_text_pdfplumber(pdf_path)
        if text.strip():
            return text
    except Exception as e:
        logger.warning(f"pdfplumber failed on {pdf_path}: {e}")

    try:
        text = extract_text_pypdf2(pdf_path)
        if text.strip():
            return text
    except Exception as e:
        logger.warning(f"PyPDF2 failed on {pdf_path}: {e}")

    logger.error(f"Could not extract any text from {pdf_path}")
    return ""
