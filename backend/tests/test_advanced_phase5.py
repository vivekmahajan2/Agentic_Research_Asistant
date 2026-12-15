"""Phase 5 tests for Hybrid Search, Context Compression, Verification, and Hybrid Routes."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

from app.agents.graph import build_agent_graph
from app.agents.planner import ExecutionPlan
from app.agents.state import create_initial_state
from app.agents.verifier import VerificationReport
from app.mcp.client import MCPToolClient
from app.rag.compressor import ContextCompressor
from app.rag.grader import ChunkGrade
from app.rag.query_rewriter import RewrittenQuery
from app.rag.retriever import DocumentIngestionPipeline, HybridRetriever
from app.rag.vectorstore import ChromaVectorStore
from mcp_server.server import mcp as mcp_server_instance


class KeywordBiasEmbeddings:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        q = query.lower()
        return [
            float(q.count("budget") + 1),
            float(q.count("langgraph") + 1),
            float(q.count("bm25") + 1),
        ]


class Phase5FakeLLM:
    """Scripted LLM supporting Planner, Grader, Rewriter, Verifier, and Tool Calling."""

    def __init__(
        self,
        plan: ExecutionPlan,
        grades: List[ChunkGrade],
        verifications: List[VerificationReport],
        tool_call: tuple[str, dict] | None = None,
    ) -> None:
        self.plan = plan
        self._grades = list(grades)
        self._verifications = list(verifications)
        self.tool_call = tool_call
        self.answer_calls = 0

    def with_structured_output(self, schema: type):  # noqa: ANN201
        parent = self

        class _Runner:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                if schema is ExecutionPlan:
                    return parent.plan
                if schema is ChunkGrade:
                    return parent._grades.pop(0) if parent._grades else ChunkGrade(
                        binary_score="yes", reason="Default relevant"
                    )
                if schema is RewrittenQuery:
                    return RewrittenQuery(
                        optimized_query="refined query", rationale="Added specifics"
                    )
                if schema is VerificationReport:
                    return parent._verifications.pop(0) if parent._verifications else VerificationReport(
                        is_grounded=True,
                        citation_accurate=True,
                        unsupported_claims=[],
                        verdict="pass",
                        reasoning="Grounded",
                    )
                raise ValueError(f"Unexpected schema: {schema}")

        return _Runner()

    def bind_tools(self, _tools: List[dict]):  # noqa: ANN201
        tool_call = self.tool_call

        class _Bound:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                calls = []
                if tool_call:
                    calls.append({"name": tool_call[0], "args": tool_call[1], "id": "c1"})
                return SimpleNamespace(content="", tool_calls=calls)

        return _Bound()

    def invoke(self, _messages):  # noqa: ANN001, ANN201
        self.answer_calls += 1
        return SimpleNamespace(
            content="Internal report states Q1 budget is 500 [report.txt, p. 1]. Doubled via calculator: 1000."
        )


def test_hybrid_retriever_combines_bm25_and_dense(tmp_path: Path) -> None:
    """HybridRetriever should rank exact lexical matches highly alongside dense vectors."""
    f1 = tmp_path / "alpha.txt"
    f1.write_text("BM25 lexical keyword matching boosts exact acronym recall like RRF-42.", encoding="utf-8")
    f2 = tmp_path / "beta.txt"
    f2.write_text("General neural networks learn representations from large corpora.", encoding="utf-8")

    embeddings = KeywordBiasEmbeddings()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="hybrid_test")
    ingester = DocumentIngestionPipeline(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
    )
    ingester.ingest_file(f1)
    ingester.ingest_file(f2)

    hybrid = HybridRetriever(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
        default_top_k=2,
        alpha=0.5,
    )
    hits = hybrid.retrieve("RRF-42 acronym BM25")
    assert len(hits) == 2
    assert hits[0].filename == "alpha.txt"


def test_context_compressor_respects_budget_and_metadata() -> None:
    """ContextCompressor should shrink long chunks while preserving metadata keys."""
    long_text = (
        "Unrelated filler sentence one. " * 25
        + "LangGraph verification detects unsupported claims accurately. "
        + "More background filler text. " * 25
    )
    docs = [
        {
            "chunk_id": "c1",
            "filename": "paper.pdf",
            "page_number": 3,
            "score": 0.85,
            "text": long_text,
        }
    ]
    compressor = ContextCompressor(max_total_chars=300)
    compressed = compressor.compress("LangGraph verification claims", docs)

    assert len(compressed) == 1
    assert len(compressed[0]["text"]) <= 350
    assert compressed[0]["filename"] == "paper.pdf"
    assert compressed[0]["page_number"] == 3
    assert "verification" in compressed[0]["text"].lower()


def test_verification_failure_triggers_revision_and_stops_cleanly(tmp_path: Path) -> None:
    """Verifier failing once should trigger revision and pass on second check."""
    doc = tmp_path / "report.txt"
    doc.write_text("Q1 budget is 500 units for research compute.", encoding="utf-8")

    embeddings = KeywordBiasEmbeddings()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="verify_test")
    DocumentIngestionPipeline(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
    ).ingest_file(doc)
    hybrid = HybridRetriever(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
    )

    llm = Phase5FakeLLM(
        plan=ExecutionPlan(
            intent="Budget lookup and doubling",
            route="hybrid_both",
            needs_retrieval=True,
            needs_tools=True,
            recommended_top_k=3,
            reasoning="Needs internal budget figure plus calculator.",
        ),
        grades=[ChunkGrade(binary_score="yes", reason="Contains Q1 budget")],
        verifications=[
            VerificationReport(
                is_grounded=False,
                citation_accurate=True,
                unsupported_claims=["Unverified multiplier"],
                verdict="revise",
                reasoning="Clarify source of multiplier",
            ),
            VerificationReport(
                is_grounded=True,
                citation_accurate=True,
                unsupported_claims=[],
                verdict="pass",
                reasoning="All claims supported",
            ),
        ],
        tool_call=("calculator", {"expression": "500 * 2"}),
    )

    mcp_client = MCPToolClient(server_target=mcp_server_instance)
    graph = build_agent_graph(
        llm=llm,  # type: ignore[arg-type]
        retriever=hybrid,
        mcp_client=mcp_client,
        enable_verification=True,
    )

    # Set max_retrieval_attempts=1 so verifier routes directly to revise_answer
    state = create_initial_state(
        query="What is double our Q1 budget?",
        conversation_history=[{"role": "user", "content": "We are reviewing Q1 budget."}],
        max_retrieval_attempts=1,
        max_verification_attempts=2,
    )
    result = graph.invoke(state)

    assert result["route"] == "hybrid_both"
    assert result["verification_status"] == "passed"
    assert result["verification_attempts"] == 2
    assert result["tool_results"][0]["output"]["result"] == 1000
    assert [s["node"] for s in result["execution_trace"]] == [
        "planner",
        "retriever",
        "grader",
        "mcp_tools",
        "generate_answer",
        "verifier",
        "generate_answer",
        "verifier",
    ]
