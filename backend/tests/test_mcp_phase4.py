"""Phase 4 tests for MCP tools, FastMCP server discovery, and LangGraph tool execution."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

import httpx

from app.agents.graph import build_agent_graph
from app.agents.planner import ExecutionPlan
from app.agents.state import create_initial_state
from app.mcp.client import MCPToolClient
from app.mcp.discovery import convert_mcp_tools_to_openai_tools
from app.rag.retriever import VectorRetriever
from app.rag.vectorstore import ChromaVectorStore
from mcp_server.server import mcp as mcp_server_instance
from mcp_server.tools.calculator import run_calculator
from mcp_server.tools.github_search import run_github_search
from mcp_server.tools.web_search import run_web_search


class DummyEmbeddings:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> List[float]:
        return [1.0, 0.0]


class ToolSelectingFakeLLM:
    """Simulates ChatGroq with .with_structured_output(), .bind_tools(), and .invoke()."""

    def __init__(self, plan: ExecutionPlan, selected_tool_name: str, selected_args: dict) -> None:
        self.plan = plan
        self.selected_tool_name = selected_tool_name
        self.selected_args = selected_args
        self.bound_tools: List[dict] = []

    def with_structured_output(self, schema: type):  # noqa: ANN201
        plan = self.plan

        class _PlannerRunner:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                if schema is ExecutionPlan:
                    return plan
                raise ValueError(f"Unexpected schema: {schema}")

        return _PlannerRunner()

    def bind_tools(self, tools: List[dict]):  # noqa: ANN201
        self.bound_tools = tools
        tool_name = self.selected_tool_name
        tool_args = self.selected_args

        class _BoundRunner:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                return SimpleNamespace(
                    content="",
                    tool_calls=[{"name": tool_name, "args": tool_args, "id": "call_1"}],
                )

        return _BoundRunner()

    def invoke(self, _messages):  # noqa: ANN001, ANN201
        return SimpleNamespace(
            content="Based on the External Tool Result from calculator, the answer is 112."
        )


def test_calculator_safe_arithmetic_and_injection_blocking() -> None:
    """Calculator must compute valid math and block arbitrary code/builtins."""
    ok = run_calculator("(12 * 8) + sqrt(256)")
    assert ok["success"] is True
    assert ok["result"] == 112

    div_zero = run_calculator("10 / 0")
    assert div_zero["success"] is False
    assert "Division by zero" in div_zero["error"]

    for malicious in [
        "__import__('os').system('echo pwn')",
        "open('secret.txt').read()",
        "9 ** 99999",
        "eval('1+1')",
    ]:
        blocked = run_calculator(malicious)
        assert blocked["success"] is False
        assert blocked["result"] is None


def test_web_search_validation_and_mocked_results() -> None:
    """Web search should reject empty queries and normalize DDGS responses."""
    empty = run_web_search("   ")
    assert empty["success"] is False

    fake_hits = [
        {"title": "LangGraph Docs", "href": "https://langchain.com", "body": "Stateful graphs."}
    ]
    with patch("mcp_server.tools.web_search.DDGS") as mock_ddgs:
        mock_ddgs.return_value.text.return_value = fake_hits
        result = run_web_search("LangGraph", max_results=3)

    assert result["success"] is True
    assert len(result["results"]) == 1
    assert result["results"][0]["url"] == "https://langchain.com"


def test_github_search_validation_and_mocked_response() -> None:
    """GitHub search should reject empty queries and parse repository metadata."""
    empty = run_github_search("")
    assert empty["success"] is False

    mock_payload = {
        "items": [
            {
                "full_name": "langchain-ai/langgraph",
                "description": "Build resilient language agents as graphs.",
                "html_url": "https://github.com/langchain-ai/langgraph",
                "stargazers_count": 12000,
                "language": "Python",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        ]
    }
    mock_response = httpx.Response(
        200,
        json=mock_payload,
        request=httpx.Request("GET", "https://api.github.com/search/repositories"),
    )
    with patch("mcp_server.tools.github_search.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response
        result = run_github_search("langgraph", max_results=2)

    assert result["success"] is True
    assert result["results"][0]["name"] == "langchain-ai/langgraph"
    assert result["results"][0]["stars"] == 12000


def test_fastmcp_dynamic_discovery_and_execution() -> None:
    """MCPToolClient should discover all 4 registered tools and execute calculator."""
    client = MCPToolClient(server_target=mcp_server_instance)
    specs = client.list_tools()

    names = {spec.name for spec in specs}
    assert names == {"web_search", "calculator", "document_search", "github_search"}

    openai_tools = convert_mcp_tools_to_openai_tools(specs)
    assert len(openai_tools) == 4
    assert all(t["type"] == "function" for t in openai_tools)

    calc_res = client.call_tool("calculator", {"expression": "15 * 3 + 5"})
    assert calc_res["success"] is True
    assert calc_res["output"]["result"] == 50


def test_langgraph_routes_to_mcp_tool_executor_and_synthesizes_answer(tmp_path: Path) -> None:
    """LangGraph should dynamically bind discovered MCP tools and call only selected tool."""
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="mcp_graph_test")
    retriever = VectorRetriever(
        embedding_service=DummyEmbeddings(),  # type: ignore[arg-type]
        vector_store=store,
    )
    mcp_client = MCPToolClient(server_target=mcp_server_instance)
    llm = ToolSelectingFakeLLM(
        plan=ExecutionPlan(
            intent="Arithmetic calculation",
            route="mcp_tools",
            needs_retrieval=False,
            needs_tools=True,
            reasoning="Query requires arithmetic computation.",
        ),
        selected_tool_name="calculator",
        selected_args={"expression": "(12 * 8) + sqrt(256)"},
    )

    graph = build_agent_graph(
        llm=llm,  # type: ignore[arg-type]
        retriever=retriever,
        mcp_client=mcp_client,
        enable_verification=False,
    )
    result = graph.invoke(create_initial_state("What is (12 * 8) + sqrt(256)?"))

    assert len(llm.bound_tools) == 4
    assert result["route"] == "mcp_tools"
    assert len(result["selected_tools"]) == 1
    assert result["selected_tools"][0]["name"] == "calculator"
    assert result["tool_results"][0]["output"]["result"] == 112
    assert "112" in result["final_answer"]
    assert [s["node"] for s in result["execution_trace"]] == [
        "planner",
        "mcp_tools",
        "generate_answer",
    ]
