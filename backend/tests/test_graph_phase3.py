"""Phase 3 tests for LangGraph workflow, state transitions, and conditional routing."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

from app.agents.graph import build_agent_graph
from app.agents.planner import ExecutionPlan
from app.agents.state import create_initial_state
from app.rag.grader import ChunkGrade
from app.rag.query_rewriter import RewrittenQuery
from app.rag.retriever import DocumentIngestionPipeline, VectorRetriever
from app.rag.vectorstore import ChromaVectorStore


class FakeEmbeddings:
    """Deterministic embedding stub for offline LangGraph tests."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        q = query.lower()
        return [
            float(q.count("langgraph") + 1),
            float(q.count("rewrite") + 1),
            float(q.count("memory") + 1),
        ]


class ScriptedStructuredLLM:
    """Test double simulating ChatGroq with .with_structured_output() and .invoke()."""

    def __init__(self, plan: ExecutionPlan, grades: List[ChunkGrade], rewritten: str = "optimized langgraph query") -> None:
        self.plan = plan
        self._grades = list(grades)
        self.rewritten = rewritten
        self.invoke_calls: List[Any] = []

    def with_structured_output(self, schema: type):  # noqa: ANN201
        parent = self

        class _Runner:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                if schema is ExecutionPlan:
                    return parent.plan
                if schema is ChunkGrade:
                    if parent._grades:
                        return parent._grades.pop(0)
                    return ChunkGrade(binary_score="no", reason="No more scripted grades")
                if schema is RewrittenQuery:
                    return RewrittenQuery(
                        optimized_query=parent.rewritten,
                        rationale="Expanded query terms",
                    )
                raise ValueError(f"Unsupported schema in test double: {schema}")

        return _Runner()

    def invoke(self, messages):  # noqa: ANN001, ANN201
        self.invoke_calls.append(messages)
        return SimpleNamespace(
            content="LangGraph uses conditional edges to route retrieval [notes.txt, p. 1]."
        )


def _setup_retriever(tmp_path: Path) -> VectorRetriever:
    doc = tmp_path / "notes.txt"
    doc.write_text(
        "LangGraph uses conditional edges to route retrieval and query rewriting.",
        encoding="utf-8",
    )
    embeddings = FakeEmbeddings()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="phase3_test")
    DocumentIngestionPipeline(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
    ).ingest_file(doc)
    return VectorRetriever(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
        default_top_k=2,
    )


def test_graph_direct_answer_skips_retrieval(tmp_path: Path) -> None:
    """Planner routing to direct_answer should bypass retriever and grader."""
    retriever = _setup_retriever(tmp_path)
    llm = ScriptedStructuredLLM(
        plan=ExecutionPlan(
            intent="Greeting",
            route="direct_answer",
            needs_retrieval=False,
            needs_tools=False,
            reasoning="Simple greeting",
        ),
        grades=[],
    )
    graph = build_agent_graph(llm=llm, retriever=retriever, top_k=2, enable_verification=False)  # type: ignore[arg-type]
    result = graph.invoke(create_initial_state("Hello!"))

    assert result["route"] == "direct_answer"
    assert result["retrieval_attempts"] == 0
    assert [step["node"] for step in result["execution_trace"]] == [
        "planner",
        "generate_answer",
    ]


def test_graph_relevant_retrieval_generates_cited_answer(tmp_path: Path) -> None:
    """Planner -> Retriever -> Grader(relevant) -> Generate Answer."""
    retriever = _setup_retriever(tmp_path)
    llm = ScriptedStructuredLLM(
        plan=ExecutionPlan(
            intent="Document question",
            route="retrieve",
            needs_retrieval=True,
            needs_tools=False,
            reasoning="Needs knowledge base lookup",
        ),
        grades=[ChunkGrade(binary_score="yes", reason="Directly explains LangGraph")],
    )
    graph = build_agent_graph(llm=llm, retriever=retriever, top_k=2, enable_verification=False)  # type: ignore[arg-type]
    result = graph.invoke(create_initial_state("How does LangGraph route retrieval?"))

    assert result["retrieval_attempts"] == 1
    assert len(result["citations"]) == 1
    assert "notes.txt" in result["final_answer"]
    assert [step["node"] for step in result["execution_trace"]] == [
        "planner",
        "retriever",
        "grader",
        "generate_answer",
    ]


def test_graph_rewrites_query_and_respects_max_attempts(tmp_path: Path) -> None:
    """Irrelevant grades should trigger query rewriting and stop at max_retrieval_attempts."""
    retriever = _setup_retriever(tmp_path)
    llm = ScriptedStructuredLLM(
        plan=ExecutionPlan(
            intent="Document question",
            route="retrieve",
            needs_retrieval=True,
            needs_tools=False,
            reasoning="Needs knowledge base lookup",
        ),
        grades=[
            ChunkGrade(binary_score="no", reason="Off topic attempt 1"),
            ChunkGrade(binary_score="yes", reason="Relevant after rewrite"),
        ],
        rewritten="LangGraph conditional edges retrieval",
    )
    graph = build_agent_graph(llm=llm, retriever=retriever, top_k=2, enable_verification=False)  # type: ignore[arg-type]
    result = graph.invoke(
        create_initial_state("How does it route?", max_retrieval_attempts=3)
    )

    assert result["retrieval_attempts"] == 2
    assert result["rewritten_query"] == "LangGraph conditional edges retrieval"
    assert [step["node"] for step in result["execution_trace"]] == [
        "planner",
        "retriever",
        "grader",
        "query_rewriter",
        "retriever",
        "grader",
        "generate_answer",
    ]


def test_graph_stops_loop_at_max_retrieval_attempts_with_insufficient_evidence(
    tmp_path: Path,
) -> None:
    """When all attempts fail grading, graph must terminate without looping."""
    retriever = _setup_retriever(tmp_path)
    llm = ScriptedStructuredLLM(
        plan=ExecutionPlan(
            intent="Missing topic",
            route="retrieve",
            needs_retrieval=True,
            needs_tools=False,
            reasoning="Check KB",
        ),
        grades=[
            ChunkGrade(binary_score="no", reason="Not relevant"),
            ChunkGrade(binary_score="no", reason="Still not relevant"),
        ],
    )
    graph = build_agent_graph(llm=llm, retriever=retriever, top_k=2, enable_verification=False)  # type: ignore[arg-type]
    result = graph.invoke(
        create_initial_state("Unknown question", max_retrieval_attempts=2)
    )

    assert result["retrieval_attempts"] == 2
    assert result["verification_status"] == "insufficient_evidence"
    assert "Sufficient evidence is unavailable" in result["final_answer"]
