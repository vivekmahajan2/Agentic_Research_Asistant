"""Document ingestion orchestration and dense + hybrid similarity retrieval."""

import re
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from app.rag.chunking import chunk_document
from app.rag.embeddings import EmbeddingService
from app.rag.ingestion import load_and_extract_document
from app.rag.vectorstore import ChromaVectorStore
from app.utils.exceptions import DuplicateDocumentError
from app.utils.logging import get_logger

logger = get_logger(__name__)

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize_for_bm25(text: str) -> List[str]:
    return _BM25_TOKEN_RE.findall(text.lower())


class IngestionResult(BaseModel):
    """Summary returned after ingesting a document into the vector store."""

    document_id: str
    filename: str
    file_type: str
    file_hash: str
    page_count: int
    chunk_count: int


class RetrievedChunk(BaseModel):
    """Structured representation of a retrieved chunk and its relevance score."""

    chunk_id: str
    text: str
    score: float
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any]


class DocumentIngestionPipeline:
    """Coordinates document extraction, chunking, embedding, and ChromaDB storage."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        max_upload_size_mb: int = 20,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_upload_size_mb = max_upload_size_mb

    def ingest_file(
        self,
        file_path: Path,
        original_filename: str | None = None,
    ) -> IngestionResult:
        """Validate, extract, chunk, embed, and store a document if not already indexed."""
        document = load_and_extract_document(
            file_path=file_path,
            max_upload_size_mb=self.max_upload_size_mb,
            original_filename=original_filename,
        )

        if self.vector_store.document_exists(document.file_hash):
            raise DuplicateDocumentError(
                f"Document '{document.filename}' has already been ingested (id={document.document_id})."
            )

        chunks = chunk_document(
            document=document,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        embeddings = self.embedding_service.embed_documents(
            [chunk.text for chunk in chunks]
        )
        stored_count = self.vector_store.add_chunks(chunks=chunks, embeddings=embeddings)

        return IngestionResult(
            document_id=document.document_id,
            filename=document.filename,
            file_type=document.file_type,
            file_hash=document.file_hash,
            page_count=document.page_count,
            chunk_count=stored_count,
        )


class VectorRetriever:
    """Performs dense semantic similarity search against ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        default_top_k: int = 5,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: Dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> List[RetrievedChunk]:
        """Embed the query and return ranked chunks matching optional metadata filters."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        k = top_k or self.default_top_k
        query_embedding = self.embedding_service.embed_query(cleaned_query)
        raw_hits = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=k,
            metadata_filter=metadata_filter,
        )

        results: List[RetrievedChunk] = []
        for hit in raw_hits:
            score = float(hit["score"])
            if score < min_score:
                continue
            meta = hit["metadata"]
            results.append(
                RetrievedChunk(
                    chunk_id=str(hit["chunk_id"]),
                    text=str(hit["text"]),
                    score=score,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    metadata=meta,
                )
            )

        logger.info(
            "Retrieved %d chunks for query (top_k=%d, min_score=%.2f).",
            len(results),
            k,
            min_score,
        )
        return results


class HybridRetriever:
    """Combines dense vector similarity with BM25 lexical search via Reciprocal Rank Fusion."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        default_top_k: int = 5,
        alpha: float = 0.6,
        rrf_k: int = 60,
    ) -> None:
        self.vector_retriever = VectorRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
            default_top_k=default_top_k,
        )
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.alpha = max(0.0, min(1.0, alpha))
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: Dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> List[RetrievedChunk]:
        """Fuse dense vector ranking and BM25 lexical ranking using RRF."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        k = top_k or self.default_top_k
        candidate_k = max(k * 2, 10)

        dense_hits = self.vector_retriever.retrieve(
            query=cleaned_query,
            top_k=candidate_k,
            metadata_filter=metadata_filter,
            min_score=0.0,
        )

        all_chunks = self.vector_store.get_all_chunks(metadata_filter=metadata_filter)
        if not all_chunks:
            return [h for h in dense_hits if h.score >= min_score][:k]

        tokenized_corpus = [_tokenize_for_bm25(str(c["text"])) for c in all_chunks]
        query_tokens = _tokenize_for_bm25(cleaned_query)

        bm25_ranked: List[Dict[str, Any]] = []
        if query_tokens and any(tokenized_corpus):
            bm25 = BM25Okapi(tokenized_corpus)
            bm25_scores = bm25.get_scores(query_tokens)
            scored_indices = sorted(
                range(len(all_chunks)),
                key=lambda idx: float(bm25_scores[idx]),
                reverse=True,
            )
            for idx in scored_indices[:candidate_k]:
                if float(bm25_scores[idx]) > 0.0:
                    bm25_ranked.append(all_chunks[idx])

        rrf_scores: Dict[str, float] = {}
        chunk_lookup: Dict[str, RetrievedChunk] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                self.alpha / (self.rrf_k + rank)
            )
            chunk_lookup[hit.chunk_id] = hit

        for rank, raw in enumerate(bm25_ranked, start=1):
            cid = str(raw["chunk_id"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (
                (1.0 - self.alpha) / (self.rrf_k + rank)
            )
            if cid not in chunk_lookup:
                meta = raw["metadata"]
                chunk_lookup[cid] = RetrievedChunk(
                    chunk_id=cid,
                    text=str(raw["text"]),
                    score=0.0,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    metadata=meta,
                )

        max_possible_rrf = 1.0 / (self.rrf_k + 1)
        ordered_ids = sorted(
            rrf_scores.keys(),
            key=lambda cid: rrf_scores[cid],
            reverse=True,
        )

        fused_results: List[RetrievedChunk] = []
        for cid in ordered_ids:
            base = chunk_lookup[cid]
            normalized_rrf = min(1.0, round(rrf_scores[cid] / max_possible_rrf, 4))
            # Keep the higher of dense similarity and normalized RRF so thresholds stay intuitive
            final_score = max(base.score, normalized_rrf)
            if final_score < min_score:
                continue
            fused_results.append(
                base.model_copy(update={"score": round(final_score, 4)})
            )
            if len(fused_results) >= k:
                break

        logger.info(
            "HybridRetriever returned %d chunks (dense=%d, bm25=%d).",
            len(fused_results),
            len(dense_hits),
            len(bm25_ranked),
        )
        return fused_results
