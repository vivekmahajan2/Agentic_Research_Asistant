"""LangGraph StateGraph construction for the Advanced Agentic RAG workflow."""

from typing import List, Optional, Union

from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.nodes import (
    AnswerGeneratorNode,
    GraderNode,
    MCPPlaceholderNode,
    MCPToolExecutorNode,
    QueryRewriterNode,
    RetrieverNode,
)
from app.agents.planner import PlannerNode
from app.agents.router import (
    route_after_grading,
    route_after_planner,
    route_after_verification,
)
from app.agents.state import AgentState
from app.agents.verifier import AnswerVerifierNode
from app.mcp.client import MCPToolClient
from app.mcp.discovery import MCPToolSpec
from app.rag.compressor import ContextCompressor
from app.rag.grader import DocumentGrader
from app.rag.query_rewriter import QueryRewriter
from app.rag.retriever import HybridRetriever, VectorRetriever
from app.utils.logging import get_logger

logger = get_logger(__name__)

RetrieverLike = Union[VectorRetriever, HybridRetriever]


def build_agent_graph(
    llm: ChatGroq,
    retriever: RetrieverLike,
    top_k: int = 5,
    has_indexed_documents: bool = True,
    mcp_client: Optional[MCPToolClient] = None,
    discovered_tools: Optional[List[MCPToolSpec]] = None,
    context_max_chars: int = 6000,
    enable_verification: bool = True,
) -> CompiledStateGraph:
    """Build and compile the Advanced Agentic RAG LangGraph workflow."""
    tool_specs = discovered_tools
    if mcp_client is not None and tool_specs is None:
        try:
            tool_specs = mcp_client.list_tools()
        except Exception as exc:
            logger.warning("Initial MCP tool discovery failed (will retry on execution): %s", exc)
            tool_specs = []

    planner_node = PlannerNode(
        llm=llm,
        has_indexed_documents=has_indexed_documents,
        available_tools=tool_specs,
    )
    retriever_node = RetrieverNode(retriever=retriever, top_k=top_k)
    grader_node = GraderNode(grader=DocumentGrader(llm=llm))
    rewriter_node = QueryRewriterNode(rewriter=QueryRewriter(llm=llm))
    mcp_node = (
        MCPToolExecutorNode(llm=llm, mcp_client=mcp_client, tool_specs=tool_specs)
        if mcp_client is not None
        else MCPPlaceholderNode()
    )
    answer_node = AnswerGeneratorNode(
        llm=llm,
        compressor=ContextCompressor(max_total_chars=context_max_chars),
    )

    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("grader", grader_node)
    workflow.add_node("query_rewriter", rewriter_node)
    workflow.add_node("mcp_tools", mcp_node)
    workflow.add_node("generate_answer", answer_node)

    workflow.add_edge(START, "planner")
    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "retrieve": "retriever",
            "mcp_tools": "mcp_tools",
            "direct_answer": "generate_answer",
        },
    )

    workflow.add_edge("retriever", "grader")
    workflow.add_conditional_edges(
        "grader",
        route_after_grading,
        {
            "generate": "generate_answer",
            "mcp_tools": "mcp_tools",
            "rewrite_query": "query_rewriter",
        },
    )
    workflow.add_edge("query_rewriter", "retriever")
    workflow.add_edge("mcp_tools", "generate_answer")

    if enable_verification:
        verifier_node = AnswerVerifierNode(llm=llm)
        workflow.add_node("verifier", verifier_node)
        workflow.add_edge("generate_answer", "verifier")
        workflow.add_conditional_edges(
            "verifier",
            route_after_verification,
            {
                "pass": END,
                "additional_retrieval": "query_rewriter",
                "revise_answer": "generate_answer",
            },
        )
    else:
        workflow.add_edge("generate_answer", END)

    return workflow.compile()
