"""Conditional edge routing functions for the LangGraph workflow."""

from typing import Literal

from app.agents.state import AgentState
from app.utils.logging import get_logger

logger = get_logger(__name__)


def route_after_planner(
    state: AgentState,
) -> Literal["retrieve", "mcp_tools", "direct_answer"]:
    """Route from Planner to retrieval (including hybrid_both), MCP tools, or direct answer."""
    route = state.get("route", "retrieve")
    if route == "hybrid_both":
        return "retrieve"
    if route in ("retrieve", "mcp_tools", "direct_answer"):
        return route  # type: ignore[return-value]
    logger.warning("Unexpected planner route '%s'; defaulting to 'retrieve'.", route)
    return "retrieve"


def route_after_grading(
    state: AgentState,
) -> Literal["generate", "mcp_tools", "rewrite_query"]:
    """Route after grading: proceed to tools/generation if relevant or exhausted, else rewrite."""
    grading = state.get("grading_result", {})
    is_relevant = bool(grading.get("is_relevant", False))
    attempts = int(state.get("retrieval_attempts", 0))
    max_attempts = int(state.get("max_retrieval_attempts", 3))
    route = state.get("route", "retrieve")

    if is_relevant or attempts >= max_attempts:
        if route == "hybrid_both":
            logger.info("Hybrid route: retrieval phase finished -> routing to mcp_tools.")
            return "mcp_tools"
        logger.info("Routing to generate_answer (is_relevant=%s, attempts=%d/%d).", is_relevant, attempts, max_attempts)
        return "generate"

    logger.info(
        "Retrieved chunks graded irrelevant (attempt %d/%d) -> routing to query_rewriter.",
        attempts,
        max_attempts,
    )
    return "rewrite_query"


def route_after_verification(
    state: AgentState,
) -> Literal["pass", "additional_retrieval", "revise_answer"]:
    """Route after Answer Verification: finish, retrieve more, or revise answer."""
    status = state.get("verification_status", "passed")
    if status in ("passed", "not_applicable", "insufficient_evidence"):
        return "pass"

    v_attempts = int(state.get("verification_attempts", 0))
    max_v_attempts = int(state.get("max_verification_attempts", 2))
    if v_attempts >= max_v_attempts:
        logger.warning(
            "Max verification attempts (%d/%d) reached; ending workflow.",
            v_attempts,
            max_v_attempts,
        )
        return "pass"

    r_attempts = int(state.get("retrieval_attempts", 0))
    max_r_attempts = int(state.get("max_retrieval_attempts", 3))
    route = state.get("route", "retrieve")
    if route in ("retrieve", "hybrid_both") and r_attempts < max_r_attempts:
        logger.info("Verification failed -> triggering additional retrieval via query_rewriter.")
        return "additional_retrieval"

    logger.info("Verification failed -> routing to revise answer.")
    return "revise_answer"
