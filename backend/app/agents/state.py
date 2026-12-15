"""Shared state schema for the LangGraph Agentic RAG workflow."""

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Shared graph state passed between all LangGraph nodes."""

    # Input & conversation context
    query: str
    conversation_history: List[Dict[str, str]]

    # Planning & routing
    plan: Dict[str, Any]
    route: str

    # Retrieval & grading
    rewritten_query: str
    retrieved_documents: List[Dict[str, Any]]
    relevant_documents: List[Dict[str, Any]]
    grading_result: Dict[str, Any]
    retrieval_attempts: int
    max_retrieval_attempts: int

    # MCP tools (populated in Phase 4)
    selected_tools: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]

    # Output & verification
    final_answer: str
    citations: List[Dict[str, Any]]
    verification_status: str
    verification_attempts: int
    max_verification_attempts: int
    verification_feedback: str

    # Observability & error tracking
    execution_trace: List[Dict[str, Any]]
    error: Optional[str]


def create_initial_state(
    query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    max_retrieval_attempts: int = 3,
    max_verification_attempts: int = 2,
) -> AgentState:
    """Create a well-formed initial AgentState for a new user query."""
    return AgentState(
        query=query,
        conversation_history=conversation_history or [],
        plan={},
        route="",
        rewritten_query=query,
        retrieved_documents=[],
        relevant_documents=[],
        grading_result={},
        retrieval_attempts=0,
        max_retrieval_attempts=max_retrieval_attempts,
        selected_tools=[],
        tool_results=[],
        final_answer="",
        citations=[],
        verification_status="pending",
        verification_attempts=0,
        max_verification_attempts=max_verification_attempts,
        verification_feedback="",
        execution_trace=[],
        error=None,
    )
