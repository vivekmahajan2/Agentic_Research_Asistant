"""Document ingestion: validation, text extraction (PDF/TXT), and cleaning."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.utils.exceptions import DocumentProcessingError
from app.utils.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


@dataclass(frozen=True)
class ExtractedPage:
    """Represents cleaned text extracted from a single page or text document."""

    page_number: int
    text: str


@dataclass(frozen=True)
class IngestedDocument:
    """Represents a validated and extracted document ready for chunking."""

    document_id: str
    filename: str
    file_type: str
    file_hash: str
    page_count: int
    pages: List[ExtractedPage]


def compute_file_hash(content: bytes) -> str:
    """Compute a SHA-256 hex digest for deduplication."""
    return hashlib.sha256(content).hexdigest()


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters from extracted text."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse repeated horizontal whitespace while keeping paragraph breaks
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_text_from_pdf(file_path: Path) -> List[ExtractedPage]:
    """Extract and clean text page by page from a PDF file."""
    try:
        reader = PdfReader(str(file_path))
    except PdfReadError as exc:
        raise DocumentProcessingError(
            f"Corrupted or unreadable PDF file '{file_path.name}': {exc}"
        ) from exc
    except Exception as exc:
        raise DocumentProcessingError(
            f"Failed to open PDF file '{file_path.name}': {exc}"
        ) from exc

    if reader.is_encrypted:
        raise DocumentProcessingError(
            f"Encrypted PDF '{file_path.name}' is not supported. Please provide an unencrypted PDF."
        )

    if len(reader.pages) == 0:
        raise DocumentProcessingError(f"PDF file '{file_path.name}' contains no pages.")

    pages: List[ExtractedPage] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning(
                "Could not extract text from page %d of %s: %s",
                index,
                file_path.name,
                exc,
            )
            raw_text = ""

        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append(ExtractedPage(page_number=index, text=cleaned))

    if not pages:
        raise DocumentProcessingError(
            f"No extractable text found in PDF '{file_path.name}' (it may be scanned or empty)."
        )

    return pages


def extract_text_from_txt(file_path: Path) -> List[ExtractedPage]:
    """Extract and clean text from a plain-text (.txt) file."""
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise DocumentProcessingError(
            f"Could not read text file '{file_path.name}': {exc}"
        ) from exc

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1", errors="replace")

    cleaned = clean_text(decoded)
    if not cleaned:
        raise DocumentProcessingError(
            f"Text file '{file_path.name}' is empty or contains only whitespace."
        )

    return [ExtractedPage(page_number=1, text=cleaned)]


def load_and_extract_document(
    file_path: Path,
    max_upload_size_mb: int = 20,
    original_filename: str | None = None,
) -> IngestedDocument:
    """Validate a PDF/TXT file and return its extracted pages and metadata."""
    if not file_path.exists() or not file_path.is_file():
        raise DocumentProcessingError(f"File not found: '{file_path}'.")

    filename = original_filename or file_path.name
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type '{extension}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    raw_bytes = file_path.read_bytes()
    if not raw_bytes:
        raise DocumentProcessingError(f"Uploaded file '{filename}' is empty (0 bytes).")

    max_bytes = max_upload_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise DocumentProcessingError(
            f"File '{filename}' exceeds maximum allowed size of {max_upload_size_mb} MB."
        )

    file_hash = compute_file_hash(raw_bytes)
    document_id = f"doc_{file_hash[:16]}"

    if extension == ".pdf":
        pages = extract_text_from_pdf(file_path)
    else:
        pages = extract_text_from_txt(file_path)

    logger.info(
        "Extracted document '%s' (id=%s, type=%s, non_empty_pages=%d)",
        filename,
        document_id,
        extension.lstrip("."),
        len(pages),
    )

    return IngestedDocument(
        document_id=document_id,
        filename=filename,
        file_type=extension.lstrip("."),
        file_hash=file_hash,
        page_count=len(pages),
        pages=pages,
    )
