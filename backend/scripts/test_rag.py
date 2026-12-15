"""Standalone CLI script to verify the Phase 2 Traditional RAG pipeline."""

import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_groq import ChatGroq  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.rag.embeddings import EmbeddingService  # noqa: E402
from app.rag.qa_pipeline import BasicRAGPipeline  # noqa: E402
from app.rag.retriever import DocumentIngestionPipeline, VectorRetriever  # noqa: E402
from app.rag.vectorstore import ChromaVectorStore  # noqa: E402
from app.utils.exceptions import DuplicateDocumentError  # noqa: E402


def main() -> int:
    """Ingest a sample document, test retrieval, and run QA with Groq."""
    settings = get_settings()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        sample_file = tmp_path / "langgraph_overview.txt"
        sample_file.write_text(
            "Agentic RAG combines retrieval-augmented generation with stateful "
            "reasoning loops. LangGraph models workflows as directed graphs with "
            "nodes and conditional edges. ChromaDB stores dense vector embeddings "
            "for semantic similarity search using all-MiniLM-L6-v2.",
            encoding="utf-8",
        )

        embedding_service = EmbeddingService(model_name=settings.embedding_model_name)
        vector_store = ChromaVectorStore(
            persist_dir=tmp_path / "chroma_db",
            collection_name="phase2_verification",
        )
        ingestion_pipeline = DocumentIngestionPipeline(
            embedding_service=embedding_service,
            vector_store=vector_store,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        result = ingestion_pipeline.ingest_file(sample_file)
        print(
            f"Ingested: {result.filename} | id={result.document_id} | chunks={result.chunk_count}"
        )

        try:
            ingestion_pipeline.ingest_file(sample_file)
            print("ERROR: Duplicate ingestion should have been rejected.")
            return 1
        except DuplicateDocumentError:
            print("Duplicate check passed: re-ingesting identical content was blocked.")

        retriever = VectorRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
            default_top_k=3,
        )
        hits = retriever.retrieve("What does ChromaDB store?")
        print(f"Retrieved {len(hits)} chunk(s). Top score: {hits[0].score}")

        if not settings.is_groq_configured:
            print(
                "SKIPPED LLM QA: GROQ_API_KEY is not configured in backend/.env. "
                "Add your key to test live answer generation."
            )
            return 0

        llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=settings.groq_temperature,
            max_tokens=settings.groq_max_tokens,
            timeout=settings.groq_timeout_seconds,
        )
        qa_pipeline = BasicRAGPipeline(
            retriever=retriever,
            llm=llm,
            model_name=settings.groq_model,
        )
        qa_result = qa_pipeline.answer("How does LangGraph model workflows?")
        print("\nAnswer:")
        print(qa_result.answer)
        print("\nCitations:", [f"{c.filename} (p.{c.page_number})" for c in qa_result.citations])
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
