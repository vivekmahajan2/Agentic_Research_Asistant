"""Text chunking with metadata preservation for RAG indexing."""

from dataclasses import dataclass
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.ingestion import IngestedDocument
from app.utils.exceptions import DocumentProcessingError
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a single chunked segment of a document with metadata."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any]


def chunk_document(
    document: IngestedDocument,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[DocumentChunk]:
    """Split an IngestedDocument into overlapping chunks while preserving metadata."""
    if chunk_overlap >= chunk_size:
        raise DocumentProcessingError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[DocumentChunk] = []
    global_chunk_index = 0

    for page in document.pages:
        page_splits = splitter.split_text(page.text)
        for split_text in page_splits:
            cleaned_chunk = split_text.strip()
            if not cleaned_chunk:
                continue

            chunk_id = f"{document.document_id}_p{page.page_number}_c{global_chunk_index}"
            metadata: Dict[str, Any] = {
                "document_id": document.document_id,
                "filename": document.filename,
                "file_type": document.file_type,
                "file_hash": document.file_hash,
                "page_number": page.page_number,
                "chunk_index": global_chunk_index,
                "char_count": len(cleaned_chunk),
            }
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=cleaned_chunk,
                    metadata=metadata,
                )
            )
            global_chunk_index += 1

    if not chunks:
        raise DocumentProcessingError(
            f"Document '{document.filename}' produced zero valid text chunks."
        )

    logger.info(
        "Chunked '%s' into %d chunks (chunk_size=%d, overlap=%d)",
        document.filename,
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks
