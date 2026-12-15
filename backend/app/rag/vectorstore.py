"""ChromaDB persistent vector store wrapper."""

from pathlib import Path
from typing import Any, Dict, List

import chromadb

from app.rag.chunking import DocumentChunk
from app.utils.exceptions import VectorStoreError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class ChromaVectorStore:
    """Manages storage, similarity search, and deletion of chunks in ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "research_documents",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name

        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB at '{self.persist_dir}': {exc}"
            ) from exc

    def document_exists(self, file_hash: str) -> bool:
        """Check whether a document with the given SHA-256 hash is already stored."""
        try:
            result = self._collection.get(
                where={"file_hash": file_hash},
                limit=1,
                include=[],
            )
            return len(result.get("ids", [])) > 0
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to check document existence in ChromaDB: {exc}"
            ) from exc

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
        batch_size: int = 100,
    ) -> int:
        """Store document chunks and their precomputed embeddings in batches."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        try:
            total_added = 0
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embeddings = embeddings[start : start + batch_size]
                self._collection.add(
                    ids=[chunk.chunk_id for chunk in batch_chunks],
                    documents=[chunk.text for chunk in batch_chunks],
                    embeddings=batch_embeddings,
                    metadatas=[chunk.metadata for chunk in batch_chunks],
                )
                total_added += len(batch_chunks)

            logger.info(
                "Stored %d chunks in ChromaDB collection '%s'.",
                total_added,
                self.collection_name,
            )
            return total_added
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to add chunks to ChromaDB: {exc}"
            ) from exc

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        metadata_filter: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        """Query ChromaDB for top-k most similar chunks with cosine similarity scores."""
        try:
            count = self._collection.count()
            if count == 0:
                return []

            effective_k = min(top_k, count)
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": effective_k,
                "include": ["documents", "metadatas", "distances"],
            }
            if metadata_filter:
                query_kwargs["where"] = metadata_filter

            results = self._collection.query(**query_kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB similarity query failed: {exc}"
            ) from exc

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        formatted: List[Dict[str, Any]] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            formatted.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata or {},
                    "score": round(similarity, 4),
                }
            )
        return formatted

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return summary metadata for all unique documents stored in the collection."""
        try:
            data = self._collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to list documents from ChromaDB: {exc}"
            ) from exc

        metadatas = data.get("metadatas") or []
        by_doc: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            doc_id = str(meta.get("document_id", ""))
            if not doc_id:
                continue
            if doc_id not in by_doc:
                by_doc[doc_id] = {
                    "document_id": doc_id,
                    "filename": meta.get("filename", "unknown"),
                    "file_type": meta.get("file_type", "unknown"),
                    "file_hash": meta.get("file_hash", ""),
                    "chunk_count": 0,
                    "pages": set(),
                }
            by_doc[doc_id]["chunk_count"] += 1
            if meta.get("page_number") is not None:
                by_doc[doc_id]["pages"].add(int(meta["page_number"]))

        summaries: List[Dict[str, Any]] = []
        for doc in by_doc.values():
            summaries.append(
                {
                    "document_id": doc["document_id"],
                    "filename": doc["filename"],
                    "file_type": doc["file_type"],
                    "file_hash": doc["file_hash"],
                    "chunk_count": doc["chunk_count"],
                    "page_count": len(doc["pages"]),
                }
            )
        return summaries

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks associated with a document_id and return deleted count."""
        try:
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids_to_delete = existing.get("ids") or []
            if not ids_to_delete:
                return 0

            self._collection.delete(where={"document_id": document_id})
            logger.info(
                "Deleted %d chunks for document_id='%s'.",
                len(ids_to_delete),
                document_id,
            )
            return len(ids_to_delete)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete document '{document_id}' from ChromaDB: {exc}"
            ) from exc

    def count_chunks(self) -> int:
        """Return the total number of stored chunks in the collection."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to count chunks in ChromaDB: {exc}"
            ) from exc

    def get_all_chunks(
        self,
        metadata_filter: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        """Fetch stored chunk texts and metadata (used for BM25 hybrid indexing)."""
        try:
            kwargs: Dict[str, Any] = {"include": ["documents", "metadatas"]}
            if metadata_filter:
                kwargs["where"] = metadata_filter
            data = self._collection.get(**kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to fetch chunks from ChromaDB: {exc}"
            ) from exc

        ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        chunks: List[Dict[str, Any]] = []
        for chunk_id, text, metadata in zip(ids, documents, metadatas):
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": text or "",
                    "metadata": metadata or {},
                }
            )
        return chunks
