"""Document search tool querying the local ChromaDB knowledge base."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure backend/ is importable when server.py is launched as a standalone process
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.rag.embeddings import EmbeddingService  # noqa: E402
from app.rag.retriever import VectorRetriever  # noqa: E402
from app.rag.vectorstore import ChromaVectorStore  # noqa: E402


def run_document_search(
    query: str,
    top_k: int = 5,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Search uploaded documents in ChromaDB and return ranked chunks with metadata."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "success": False,
            "query": query,
            "results": [],
            "error": "Document search query cannot be empty.",
        }

    clamped_k = max(1, min(int(top_k), 20))
    metadata_filter = {"filename": filename.strip()} if filename and filename.strip() else None

    try:
        settings = get_settings()
        embedding_service = EmbeddingService(model_name=settings.embedding_model_name)
        vector_store = ChromaVectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
        )
        retriever = VectorRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
            default_top_k=clamped_k,
        )
        chunks = retriever.retrieve(
            query=cleaned_query,
            top_k=clamped_k,
            metadata_filter=metadata_filter,
        )
        formatted: List[Dict[str, Any]] = [
            {
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "score": chunk.score,
                "text": chunk.text,
            }
            for chunk in chunks
        ]
        return {
            "success": True,
            "query": cleaned_query,
            "results": formatted,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "query": cleaned_query,
            "results": [],
            "error": f"Document search failed: {exc}",
        }
