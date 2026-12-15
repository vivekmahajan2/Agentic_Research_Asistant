"""Phase 8 evaluation script measuring retrieval, tool selection, latency, and grounding."""

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_groq import ChatGroq  # noqa: E402

from app.agents.graph import build_agent_graph  # noqa: E402
from app.agents.state import create_initial_state  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.mcp.client import MCPToolClient  # noqa: E402
from app.rag.embeddings import EmbeddingService  # noqa: E402
from app.rag.retriever import DocumentIngestionPipeline, HybridRetriever  # noqa: E402
from app.rag.vectorstore import ChromaVectorStore  # noqa: E402


def main() -> int:
    """Run the 7-category evaluation dataset and print/save an evaluation report."""
    settings = get_settings()
    if not settings.is_groq_configured:
        print("ERROR: GROQ_API_KEY is not configured in backend/.env.")
        return 1

    dataset_path = BACKEND_DIR / "tests" / "eval_dataset.json"
    cases: List[Dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        sample_doc = tmp_path / "research_notes.txt"
        sample_doc.write_text(
            "LangGraph orchestrates Agentic RAG with conditional edges between Planner, "
            "Retriever, Document Grader, Query Rewriter, MCP Tool Executor, Answer Generator, "
            "and Answer Verifier. Our Q1 research budget is 5000 USD for compute.",
            encoding="utf-8",
        )

        embeddings = EmbeddingService(model_name=settings.embedding_model_name)
        store = ChromaVectorStore(
            persist_dir=tmp_path / "chroma",
            collection_name="eval_suite",
        )
        DocumentIngestionPipeline(
            embedding_service=embeddings,
            vector_store=store,
        ).ingest_file(sample_doc)

        retriever = HybridRetriever(
            embedding_service=embeddings,
            vector_store=store,
            default_top_k=3,
        )
        llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.0,
            max_tokens=settings.groq_max_tokens,
            timeout=settings.groq_timeout_seconds,
        )
        graph = build_agent_graph(
            llm=llm,
            retriever=retriever,
            mcp_client=MCPToolClient(timeout_seconds=settings.mcp_tool_timeout_seconds),
        )

        report_rows: List[Dict[str, Any]] = []
        for case in cases:
            start = time.perf_counter()
            result = graph.invoke(
                create_initial_state(
                    query=case["query"],
                    max_retrieval_attempts=settings.max_retrieval_attempts,
                    max_verification_attempts=settings.max_verification_attempts,
                ),
                config={"recursion_limit": settings.graph_recursion_limit},
            )
            latency_ms = round((time.perf_counter() - start) * 1000, 1)

            selected = [t["name"] for t in result.get("selected_tools", [])]
            tool_success = all(t.get("success", False) for t in result.get("tool_results", []))
            row = {
                "id": case["id"],
                "category": case["category"],
                "expected_route": case["expected_route"],
                "actual_route": result.get("route"),
                "expected_tools": case["expected_tools"],
                "actual_tools": selected,
                "tool_execution_success": tool_success,
                "retrieval_attempts": result.get("retrieval_attempts", 0),
                "citation_count": len(result.get("citations", [])),
                "verification_status": result.get("verification_status"),
                "latency_ms": latency_ms,
            }
            report_rows.append(row)
            print(json.dumps(row))

        out_path = BACKEND_DIR / "eval_report.json"
        out_path.write_text(json.dumps(report_rows, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
