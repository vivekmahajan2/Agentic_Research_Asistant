"""Phase 8 tests verifying all 7 evaluation question categories end-to-end."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

import httpx

from app.agents.graph import build_agent_graph
from app.agents.planner import ExecutionPlan
from app.agents.state import create_initial_state
from app.agents.verifier import VerificationReport
from app.mcp.client import MCPToolClient
from app.rag.grader import ChunkGrade
from app.rag.query_rewriter import RewrittenQuery
from app.rag.retriever import DocumentIngestionPipeline, HybridRetriever
from app.rag.vectorstore import ChromaVectorStore
from mcp_server.server import mcp as mcp_server_instance


class EvalFakeEmbeddings:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        q = query.lower()
        return [
            float(q.count("langgraph") + 1),
            float(q.count("budget") + 1),
            float(q.count("5000") + 1),
        ]


class EvalScenarioLLM:
    """Scenario-driven LLM double for deterministic 7-category evaluation tests."""

    def __init__(
        self,
        plan: ExecutionPlan,
        grade_relevant: bool,
        tool_call: tuple[str, dict] | None = None,
        answer_text: str = "Grounded answer.",
    ) -> None:
        self.plan = plan
        self.grade_relevant = grade_relevant
        self.tool_call = tool_call
        self.answer_text = answer_text

    def with_structured_output(self, schema: type):  # noqa: ANN201
        parent = self

        class _Runner:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                if schema is ExecutionPlan:
                    return parent.plan
                if schema is ChunkGrade:
                    return ChunkGrade(
                        binary_score="yes" if parent.grade_relevant else "no",
                        reason="Relevant match" if parent.grade_relevant else "Off topic",
                    )
                if schema is RewrittenQuery:
                    return RewrittenQuery(
                        optimized_query="refined search query",
                        rationale="Clarified terms",
                    )
                if schema is VerificationReport:
                    return VerificationReport(
                        is_grounded=True,
                        citation_accurate=True,
                        unsupported_claims=[],
                        verdict="pass",
                        reasoning="Supported by retrieved context",
                    )
                raise ValueError(schema)

        return _Runner()

    def bind_tools(self, _tools: List[dict]):  # noqa: ANN201
        tool_call = self.tool_call

        class _Bound:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                calls = []
                if tool_call:
                    calls.append({"name": tool_call[0], "args": tool_call[1], "id": "call_eval"})
                return SimpleNamespace(content="", tool_calls=calls)

        return _Bound()

    def invoke(self, _messages):  # noqa: ANN001, ANN201
        return SimpleNamespace(content=self.answer_text)


def _setup_eval_retriever(tmp_path: Path) -> HybridRetriever:
    doc = tmp_path / "research_notes.txt"
    doc.write_text(
        "LangGraph orchestrates Agentic RAG with conditional edges between Planner, "
        "Retriever, Document Grader, Query Rewriter, and Answer Verifier. "
        "Our Q1 research budget is 5000 USD.",
        encoding="utf-8",
    )
    embeddings = EvalFakeEmbeddings()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="eval_phase8")
    DocumentIngestionPipeline(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
    ).ingest_file(doc)
    return HybridRetriever(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
        default_top_k=3,
    )


def test_eval_dataset_exists_and_covers_all_seven_categories() -> None:
    """eval_dataset.json should cover all 7 evaluation question categories."""
    dataset_path = Path(__file__).resolve().parent / "eval_dataset.json"
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(cases) == 7
    categories = {c["category"] for c in cases}
    assert categories == {
        "uploaded_documents",
        "external_web_search",
        "calculator_tool",
        "github_search",
        "multiple_sources",
        "insufficient_information",
        "irrelevant_retrieved_documents",
    }


def test_seven_evaluation_categories_end_to_end(tmp_path: Path) -> None:
    """Execute all 7 evaluation scenarios through LangGraph + HybridRetriever + FastMCP."""
    retriever = _setup_eval_retriever(tmp_path)
    mcp_client = MCPToolClient(server_target=mcp_server_instance)

    # 1. Uploaded documents
    llm_doc = EvalScenarioLLM(
        plan=ExecutionPlan(
            intent="Doc QA",
            route="retrieve",
            needs_retrieval=True,
            needs_tools=False,
            reasoning="In KB",
        ),
        grade_relevant=True,
        answer_text="LangGraph uses conditional edges [research_notes.txt, p. 1].",
    )
    res1 = build_agent_graph(llm_doc, retriever, mcp_client=mcp_client).invoke(  # type: ignore[arg-type]
        create_initial_state("How does LangGraph orchestrate grading?")
    )
    assert res1["verification_status"] == "passed"
    assert len(res1["citations"]) >= 1

    # 2. External web search (mocked DDGS)
    llm_web = EvalScenarioLLM(
        plan=ExecutionPlan(
            intent="Web search",
            route="mcp_tools",
            needs_retrieval=False,
            needs_tools=True,
            reasoning="External info",
        ),
        grade_relevant=False,
        tool_call=("web_search", {"query": "LangGraph release", "max_results": 2}),
        answer_text="According to web_search (https://langchain.com), LangGraph 1.x is stable.",
    )
    with patch("mcp_server.tools.web_search.DDGS") as mock_ddgs:
        mock_ddgs.return_value.text.return_value = [
            {"title": "LangGraph", "href": "https://langchain.com", "body": "Stable release"}
        ]
        res2 = build_agent_graph(llm_web, retriever, mcp_client=mcp_client).invoke(  # type: ignore[arg-type]
            create_initial_state("Latest LangGraph release highlights?")
        )
    assert res2["selected_tools"][0]["name"] == "web_search"
    assert res2["tool_results"][0]["success"] is True

    # 3. Calculator tool
    llm_calc = EvalScenarioLLM(
        plan=ExecutionPlan(
            intent="Math",
            route="mcp_tools",
            needs_retrieval=False,
            needs_tools=True,
            reasoning="Arithmetic",
        ),
        grade_relevant=False,
        tool_call=("calculator", {"expression": "(2450 * 0.15) + sqrt(784)"}),
        answer_text="The result is 395.5.",
    )
    res3 = build_agent_graph(llm_calc, retriever, mcp_client=mcp_client).invoke(  # type: ignore[arg-type]
        create_initial_state("Compute (2450 * 0.15) + sqrt(784).")
    )
    assert res3["tool_results"][0]["output"]["result"] == 395.5

    # 4. GitHub search (mocked HTTP)
    llm_gh = EvalScenarioLLM(
        plan=ExecutionPlan(
            intent="GitHub lookup",
            route="mcp_tools",
            needs_retrieval=False,
            needs_tools=True,
            reasoning="Public repos",
        ),
        grade_relevant=False,
        tool_call=("github_search", {"query": "agentic rag", "max_results": 1}),
        answer_text="Top repository: langchain-ai/langgraph.",
    )
    mock_gh_res = httpx.Response(
        200,
        json={
            "items": [
                {
                    "full_name": "langchain-ai/langgraph",
                    "description": "Stateful agent graphs",
                    "html_url": "https://github.com/langchain-ai/langgraph",
                    "stargazers_count": 12000,
                    "language": "Python",
                    "updated_at": "2026-01-01T00:00:00Z",
                }
            ]
        },
        request=httpx.Request("GET", "https://api.github.com/search/repositories"),
    )
    with patch("mcp_server.tools.github_search.httpx.Client") as mock_http:
        mock_http.return_value.__enter__.return_value.get.return_value = mock_gh_res
        res4 = build_agent_graph(llm_gh, retriever, mcp_client=mcp_client).invoke(  # type: ignore[arg-type]
            create_initial_state("Find Agentic RAG repos on GitHub")
        )
    assert res4["selected_tools"][0]["name"] == "github_search"
    assert res4["tool_results"][0]["output"]["results"][0]["name"] == "langchain-ai/langgraph"

    # 5. Multiple sources (hybrid_both: doc + calculator)
    llm_multi = EvalScenarioLLM(
        plan=ExecutionPlan(
            intent="Budget + 20%",
            route="hybrid_both",
            needs_retrieval=True,
            needs_tools=True,
            reasoning="Needs internal budget + math",
        ),
        grade_relevant=True,
        tool_call=("calculator", {"expression": "5000 * 1.2"}),
        answer_text="Q1 budget is 5000 [research_notes.txt, p. 1]; +20% equals 6000.",
    )
    res5 = build_agent_graph(llm_multi, retriever, mcp_client=mcp_client).invoke(  # type: ignore[arg-type]
        create_initial_state("Look up Q1 budget and add 20%")
    )
    assert res5["route"] == "hybrid_both"
    assert res5["tool_results"][0]["output"]["result"] == 6000
    assert len(res5["citations"]) == 2

    # 6 & 7. Insufficient information & irrelevant retrieved docs
    llm_irrel = EvalScenarioLLM(
        plan=ExecutionPlan(
            intent="Missing fact",
            route="retrieve",
            needs_retrieval=True,
            needs_tools=False,
            reasoning="Check KB",
        ),
        grade_relevant=False,
    )
    res6 = build_agent_graph(llm_irrel, retriever, mcp_client=mcp_client).invoke(  # type: ignore[arg-type]
        create_initial_state("Antarctica rainfall in 1842?", max_retrieval_attempts=2)
    )
    assert res6["retrieval_attempts"] == 2
    assert res6["verification_status"] == "insufficient_evidence"
    assert "Sufficient evidence is unavailable" in res6["final_answer"]
