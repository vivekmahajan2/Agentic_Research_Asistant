"""Standalone script to verify Phase 3 LangGraph workflow and conditional routing."""

import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_groq import ChatGroq  # noqa: E402

from app.agents.graph import build_agent_graph  # noqa: E402
from app.agents.state import create_initial_state  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.rag.embeddings import EmbeddingService  # noqa: E402
from app.rag.retriever import DocumentIngestionPipeline, VectorRetriever  # noqa: E402
from app.rag.vectorstore import ChromaVectorStore  # noqa: E402


def main() -> int:
    """Run sample queries through the compiled LangGraph workflow."""
    settings = get_settings()
    if not settings.is_groq_configured:
        print("ERROR: GROQ_API_KEY is not configured in backend/.env.")
        return 1

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        sample_doc = tmp_path / "agentic_rag_notes.txt"
        sample_doc.write_text(
            "Agentic RAG uses LangGraph to orchestrate planning, retrieval, "
            "relevance grading, and query rewriting. When retrieved chunks are "
            "irrelevant, the query rewriter improves the search query and retries.",
            encoding="utf-8",
        )

        embedding_service = EmbeddingService(model_name=settings.embedding_model_name)
        vector_store = ChromaVectorStore(
            persist_dir=tmp_path / "chroma_db",
            collection_name="phase3_verification",
        )
        DocumentIngestionPipeline(
            embedding_service=embedding_service,
            vector_store=vector_store,
        ).ingest_file(sample_doc)

        retriever = VectorRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
            default_top_k=3,
        )
        llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.0,
            max_tokens=settings.groq_max_tokens,
            timeout=settings.groq_timeout_seconds,
        )

        graph = build_agent_graph(llm=llm, retriever=retriever, top_k=3)

        for query in [
            "Hello!",
            "How does Agentic RAG handle irrelevant chunks?",
        ]:
            state = create_initial_state(
                query=query,
                max_retrieval_attempts=settings.max_retrieval_attempts,
            )
            result = graph.invoke(
                state,
                config={"recursion_limit": settings.graph_recursion_limit},
            )
            print(f"\n=== Query: {query} ===")
            print("Route:", result.get("route"))
            print("Attempts:", result.get("retrieval_attempts"))
            print("Trace:", [step["node"] for step in result.get("execution_trace", [])])
            print("Answer:", result.get("final_answer"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
