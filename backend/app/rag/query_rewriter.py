"""Query rewriter for optimizing poor or unsuccessful retrieval queries."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from app.utils.logging import get_logger

logger = get_logger(__name__)

REWRITER_SYSTEM_PROMPT = """You are a search query optimization specialist for a RAG system.
Rewrite the user's query so it is clearer, more specific, and better aligned with semantic and keyword document search.

Rules:
1. Preserve the user's original intent completely.
2. Expand ambiguous pronouns or vague terms using any previous failed query context.
3. Return a concise, focused search query without quotes or extra commentary."""


class RewrittenQuery(BaseModel):
    """Structured output for rewritten retrieval queries."""

    optimized_query: str = Field(description="Improved query for document retrieval")
    rationale: str = Field(description="Brief explanation of how the query was improved")


class QueryRewriter:
    """Transforms vague or unsuccessful queries into optimized retrieval queries."""

    def __init__(self, llm: ChatGroq) -> None:
        self.llm = llm

    def rewrite(
        self,
        original_query: str,
        previous_query: str = "",
        attempt: int = 1,
    ) -> RewrittenQuery:
        """Generate an improved retrieval query based on prior search attempt."""
        user_prompt = (
            f"Original User Question: {original_query}\n"
            f"Previous Retrieval Query (attempt {attempt}): {previous_query or original_query}\n\n"
            "The previous query did not return sufficiently relevant document chunks. "
            "Rewrite it into a sharper, alternative search query."
        )
        messages = [
            SystemMessage(content=REWRITER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        try:
            structured_llm = self.llm.with_structured_output(RewrittenQuery)
            result = structured_llm.invoke(messages)
            if isinstance(result, RewrittenQuery) and result.optimized_query.strip():
                logger.info(
                    "Rewrote query (attempt %d): '%s' -> '%s'",
                    attempt,
                    previous_query or original_query,
                    result.optimized_query.strip(),
                )
                return RewrittenQuery(
                    optimized_query=result.optimized_query.strip(),
                    rationale=result.rationale.strip(),
                )
        except Exception as exc:
            logger.warning("Structured query rewrite failed, using fallback: %s", exc)

        raw = self.llm.invoke(messages)
        rewritten_text = str(getattr(raw, "content", "")).strip() or original_query
        return RewrittenQuery(
            optimized_query=rewritten_text,
            rationale="Rewritten via fallback text completion.",
        )
