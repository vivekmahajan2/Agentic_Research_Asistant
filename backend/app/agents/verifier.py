"""Answer verification and hallucination detection node (Phase 5)."""

import json
from typing import Any, Dict, List, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from app.agents.prompts import VERIFIER_SYSTEM_PROMPT
from app.agents.state import AgentState
from app.utils.logging import get_logger

logger = get_logger(__name__)


class VerificationReport(BaseModel):
    """Structured hallucination & grounding check produced by AnswerVerifierNode."""

    is_grounded: bool = Field(
        description="True if all factual claims are supported by retrieved docs or tool results"
    )
    citation_accurate: bool = Field(
        description="True if cited sources match the provided evidence"
    )
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="Claims in the answer that lack evidence in the context",
    )
    verdict: Literal["pass", "revise"] = Field(
        description="'pass' if grounded and accurate, 'revise' if unsupported claims exist"
    )
    reasoning: str = Field(description="Concise verification explanation")


class AnswerVerifierNode:
    """Checks generated answers against retrieved evidence to catch hallucinations."""

    def __init__(self, llm: ChatGroq) -> None:
        self.llm = llm

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("query", "")
        route = state.get("route", "retrieve")
        final_answer = state.get("final_answer", "")
        relevant_docs = state.get("relevant_documents", [])
        tool_results = [t for t in state.get("tool_results", []) if t.get("success")]
        verification_attempts = int(state.get("verification_attempts", 0)) + 1
        trace = list(state.get("execution_trace", []))

        # Direct answers and explicit insufficient-evidence refusals need no grounding revision
        if route == "direct_answer" or state.get("verification_status") == "insufficient_evidence":
            status = (
                "not_applicable"
                if route == "direct_answer"
                else "insufficient_evidence"
            )
            trace.append(
                {
                    "node": "verifier",
                    "attempt": verification_attempts,
                    "verdict": "pass",
                    "status": status,
                }
            )
            return {
                "verification_status": status,
                "verification_attempts": verification_attempts,
                "verification_feedback": "",
                "execution_trace": trace,
            }

        evidence_parts: List[str] = []
        for idx, doc in enumerate(relevant_docs, start=1):
            evidence_parts.append(
                f"[Doc {idx}: {doc.get('filename', 'unknown')}, p.{doc.get('page_number', 1)}]\n"
                f"{doc.get('text', '')}"
            )
        for idx, tool in enumerate(tool_results, start=1):
            evidence_parts.append(
                f"[Tool {idx}: {tool.get('tool', 'unknown')}]\n"
                f"{json.dumps(tool.get('output'), ensure_ascii=False)}"
            )

        evidence_text = "\n\n".join(evidence_parts) if evidence_parts else "NO EVIDENCE PROVIDED"
        user_prompt = (
            f"User Question:\n{query}\n\n"
            f"Available Evidence:\n{evidence_text}\n\n"
            f"Generated Answer:\n{final_answer}\n\n"
            "Verify whether every factual claim in the Generated Answer is supported by Available Evidence."
        )
        messages = [
            SystemMessage(content=VERIFIER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        report: VerificationReport | None = None
        try:
            structured_llm = self.llm.with_structured_output(VerificationReport)
            res = structured_llm.invoke(messages)
            if isinstance(res, VerificationReport):
                report = res
        except Exception as exc:
            logger.warning("Structured verification failed, applying fallback: %s", exc)

        if report is None:
            report = VerificationReport(
                is_grounded=bool(evidence_parts),
                citation_accurate=bool(evidence_parts),
                unsupported_claims=[],
                verdict="pass" if evidence_parts else "revise",
                reasoning="Fallback verification check based on presence of supporting evidence.",
            )

        verification_status = "passed" if report.verdict == "pass" else "failed"
        feedback = ""
        if report.verdict == "revise":
            claims_str = "; ".join(report.unsupported_claims) or report.reasoning
            feedback = f"Remove or verify unsupported claims: {claims_str}"

        trace.append(
            {
                "node": "verifier",
                "attempt": verification_attempts,
                "verdict": report.verdict,
                "is_grounded": report.is_grounded,
                "unsupported_claims": report.unsupported_claims,
                "reasoning": report.reasoning,
            }
        )
        logger.info(
            "AnswerVerifierNode attempt %d verdict='%s' (%s)",
            verification_attempts,
            report.verdict,
            report.reasoning,
        )
        return {
            "verification_status": verification_status,
            "verification_attempts": verification_attempts,
            "verification_feedback": feedback,
            "execution_trace": trace,
        }
