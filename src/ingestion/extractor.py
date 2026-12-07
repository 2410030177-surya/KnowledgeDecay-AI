"""PDF and TXT text extraction with page number and section heading preservation."""

import re

import pymupdf

from src.db.repository import DocumentPageRecord


class TextExtractionError(Exception):
    """Raised when a document cannot be decoded or contains no readable text."""


class ScannedPDFError(TextExtractionError):
    """Raised when a PDF has pages but contains no extractable text (likely scanned)."""


_NUMBERED_HEADING_RE = re.compile(
    r"^(?:section\s+\d+[\.:]?\s+.*|\d+(?:\.\d+)*[\.\)]?\s+[A-Z].{2,80})$",
    re.IGNORECASE,
)
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,4}\s+(.{2,100})$")


def detect_section_heading(page_text: str) -> str | None:
    """Detect the primary section heading from the top lines of extracted text.

    Returns None when no clear heading pattern is present instead of guessing.
    """
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    for line in lines[:8]:
        md_match = _MARKDOWN_HEADING_RE.match(line)
        if md_match:
            return md_match.group(1).strip()

        if _NUMBERED_HEADING_RE.match(line) and len(line) <= 90:
            return line

        # Recognize short ALL-CAPS headings (e.g., "1. PURPOSE" or "SCOPE AND ELIGIBILITY").
        alpha_chars = [ch for ch in line if ch.isalpha()]
        if 4 <= len(alpha_chars) <= 60 and line.isupper() and not line.endswith("."):
            return line

    return None


def extract_pdf_pages(file_bytes: bytes) -> list[DocumentPageRecord]:
    """Extract text page-by-page from a PDF using PyMuPDF.

    Raises ScannedPDFError if the PDF has pages without extractable text,
    and TextExtractionError if the PDF is corrupted, encrypted, or empty.
    """
    try:
        pdf_doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise TextExtractionError(f"Corrupted or unreadable PDF file: {exc}") from exc

    try:
        if pdf_doc.is_encrypted:
            raise TextExtractionError(
                "Password-protected or encrypted PDF files are not supported."
            )

        if pdf_doc.page_count == 0:
            raise TextExtractionError("PDF contains zero pages.")

        pages: list[DocumentPageRecord] = []
        total_non_ws_chars = 0

        for page_index in range(pdf_doc.page_count):
            page = pdf_doc[page_index]
            raw_text = page.get_text("text") or ""
            cleaned_text = raw_text.strip()
            total_non_ws_chars += len("".join(cleaned_text.split()))
            pages.append(
                DocumentPageRecord(
                    page_number=page_index + 1,
                    section_heading=detect_section_heading(cleaned_text),
                    page_text=cleaned_text,
                )
            )

        # If pages exist but practically no text could be extracted, treat as scanned PDF.
        if total_non_ws_chars < 10:
            raise ScannedPDFError(
                "No extractable text found in this PDF. It appears to be a scanned or "
                "image-only PDF, and OCR is not enabled."
            )

        return pages
    finally:
        pdf_doc.close()


def extract_txt_pages(file_bytes: bytes) -> list[DocumentPageRecord]:
    """Extract text from a TXT file using standard Python decoding.

    Rejects binary payloads (null bytes) and whitespace-only files.
    Preserves form-feed page breaks if present; otherwise stores as page 1.
    """
    if b"\x00" in file_bytes:
        raise TextExtractionError(
            "File contains binary null bytes and does not appear to be a valid TXT file."
        )

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise TextExtractionError("Unable to decode TXT file with supported encodings.")

    if not decoded.strip():
        raise TextExtractionError("The uploaded TXT file contains no readable text.")

    raw_segments = decoded.split("\f") if "\f" in decoded else [decoded]
    pages: list[DocumentPageRecord] = []
    for idx, segment in enumerate(raw_segments, start=1):
        cleaned = segment.strip()
        if not cleaned and len(raw_segments) > 1:
            continue
        pages.append(
            DocumentPageRecord(
                page_number=len(pages) + 1 if len(raw_segments) > 1 else idx,
                section_heading=detect_section_heading(cleaned),
                page_text=cleaned,
            )
        )

    if not pages:
        raise TextExtractionError("The uploaded TXT file contains no readable text.")

    return pages
