"""Document management service for uploading, indexing, listing, and deleting files."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from app.config import Settings, get_settings
from app.rag.embeddings import EmbeddingService
from app.rag.ingestion import SUPPORTED_EXTENSIONS
from app.rag.retriever import DocumentIngestionPipeline, IngestionResult
from app.rag.vectorstore import ChromaVectorStore
from app.utils.exceptions import DocumentProcessingError, ResourceNotFoundError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class DocumentService:
    """Handles document lifecycle operations against local storage and ChromaDB."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.upload_dir = Path(settings.upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_service = embedding_service or EmbeddingService(
            model_name=settings.embedding_model_name
        )
        self.vector_store = vector_store or ChromaVectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
        )
        self.ingestion_pipeline = DocumentIngestionPipeline(
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            max_upload_size_mb=settings.max_upload_size_mb,
        )

    def upload_document(self, filename: str, content: bytes) -> IngestionResult:
        """Validate, store, and ingest an uploaded PDF or TXT file."""
        safe_name = Path(filename or "").name
        if not safe_name:
            raise DocumentProcessingError("Uploaded filename cannot be empty.")

        extension = Path(safe_name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file type '{extension}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

        if not content:
            raise DocumentProcessingError(f"Uploaded file '{safe_name}' is empty (0 bytes).")

        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise DocumentProcessingError(
                f"File '{safe_name}' exceeds maximum size of {self.settings.max_upload_size_mb} MB."
            )

        target_path = self.upload_dir / safe_name
        # Write bytes to a temporary safe file if name collides with an already indexed file
        if target_path.exists():
            stem = Path(safe_name).stem
            target_path = self.upload_dir / f"{stem}_{abs(hash(content)) % 100000}{extension}"

        target_path.write_bytes(content)
        try:
            result = self.ingestion_pipeline.ingest_file(
                file_path=target_path,
                original_filename=safe_name,
            )
            return result
        except Exception:
            target_path.unlink(missing_ok=True)
            raise

    def list_documents(self) -> Dict[str, Any]:
        """List all indexed documents and total chunk count."""
        docs: List[Dict[str, Any]] = self.vector_store.list_documents()
        return {
            "documents": docs,
            "total": len(docs),
            "total_chunks": self.vector_store.count_chunks(),
        }

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        """Delete a document's vectors from ChromaDB by document_id."""
        deleted_chunks = self.vector_store.delete_document(document_id)
        if deleted_chunks == 0:
            raise ResourceNotFoundError(
                f"Document with id '{document_id}' was not found."
            )
        logger.info("Deleted document '%s' (%d chunks).", document_id, deleted_chunks)
        return {
            "deleted": True,
            "document_id": document_id,
            "deleted_chunks": deleted_chunks,
        }


@lru_cache(maxsize=1)
def get_document_service() -> DocumentService:
    """Provide a cached DocumentService singleton for FastAPI dependency injection."""
    return DocumentService(settings=get_settings())
