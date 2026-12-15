"""LangGraph node implementations for retrieval, grading, rewriting, MCP tools, and generation."""

import json
from typing import Any, Dict, List, Optional, Union

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.agents.prompts import (
    ANSWER_GENERATOR_SYSTEM_PROMPT,
    TOOL_SELECTOR_SYSTEM_PROMPT,
)
from app.agents.state import AgentState
from app.mcp.client import MCPToolClient
from app.mcp.discovery import MCPToolSpec, convert_mcp_tools_to_openai_tools
from app.rag.compressor import ContextCompressor
from app.rag.grader import DocumentGrader
from app.rag.query_rewriter import QueryRewriter
from app.rag.retriever import HybridRetriever, VectorRetriever
from app.utils.logging import get_logger

logger = get_logger(__name__)

RetrieverLike = Union[VectorRetriever, HybridRetriever]


class RetrieverNode:
    """Retrieves candidate chunks using adaptive top-k from ChromaDB (vector or hybrid)."""

    def __init__(self, retriever: RetrieverLike, top_k: int = 5) -> None:
        self.retriever = retriever
        self.top_k = top_k

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        active_query = state.get("rewritten_query") or state.get("query", "")
        attempts = int(state.get("retrieval_attempts", 0)) + 1
        plan = state.get("plan", {}) or {}
        adaptive_k = int(plan.get("recommended_top_k") or self.top_k)
        trace = list(state.get("execution_trace", []))

        chunks = self.retriever.retrieve(query=active_query, top_k=adaptive_k)
        serialized = [chunk.model_dump() for chunk in chunks]

        trace.append(
            {
                "node": "retriever",
                "attempt": attempts,
                "query_used": active_query,
                "top_k": adaptive_k,
                "retrieved_count": len(serialized),
            }
        )
        logger.info(
            "RetrieverNode attempt %d for '%s' (top_k=%d) returned %d chunks.",
            attempts,
            active_query,
            adaptive_k,
            len(serialized),
        )
        return {
            "retrieved_documents": serialized,
            "retrieval_attempts": attempts,
            "execution_trace": trace,
        }


class GraderNode:
    """Grades retrieved documents and accumulates unique relevant chunks across iterations."""

    def __init__(self, grader: DocumentGrader) -> None:
        self.grader = grader

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("query", "")
        docs = state.get("retrieved_documents", [])
        prior_relevant = list(state.get("relevant_documents", []))
        trace = list(state.get("execution_trace", []))

        result = self.grader.grade_documents(query=query, documents=docs)

        # Accumulate and deduplicate relevant chunks across iterative retrieval rounds
        seen_ids = {str(d.get("chunk_id")) for d in prior_relevant if d.get("chunk_id")}
        merged_relevant = list(prior_relevant)
        for doc in result["relevant_documents"]:
            cid = str(doc.get("chunk_id", ""))
            if cid and cid in seen_ids:
                continue
            if cid:
                seen_ids.add(cid)
            merged_relevant.append(doc)

        grading_summary = {
            "is_relevant": len(merged_relevant) > 0,
            "relevant_count": result["relevant_count"],
            "accumulated_relevant_count": len(merged_relevant),
            "total_count": result["total_count"],
            "chunk_grades": result["chunk_grades"],
            "reasoning": result["reasoning"],
        }

        trace.append(
            {
                "node": "grader",
                "is_relevant": grading_summary["is_relevant"],
                "relevant_count": result["relevant_count"],
                "accumulated_relevant_count": len(merged_relevant),
                "total_count": result["total_count"],
                "reasoning": result["reasoning"],
            }
        )
        return {
            "relevant_documents": merged_relevant,
            "grading_result": grading_summary,
            "execution_trace": trace,
        }


class QueryRewriterNode:
    """Rewrites unsuccessful queries using conversation context to improve retrieval."""

    def __init__(self, rewriter: QueryRewriter) -> None:
        self.rewriter = rewriter

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        original_query = state.get("query", "")
        previous_query = state.get("rewritten_query", original_query)
        attempts = int(state.get("retrieval_attempts", 1))
        feedback = state.get("verification_feedback", "")
        trace = list(state.get("execution_trace", []))

        context_hint = previous_query
        if feedback:
            context_hint = f"{previous_query} (missing evidence: {feedback})"

        rewritten = self.rewriter.rewrite(
            original_query=original_query,
            previous_query=context_hint,
            attempt=attempts,
        )

        trace.append(
            {
                "node": "query_rewriter",
                "previous_query": previous_query,
                "rewritten_query": rewritten.optimized_query,
                "rationale": rewritten.rationale,
            }
        )
        return {
            "rewritten_query": rewritten.optimized_query,
            "execution_trace": trace,
        }


class MCPPlaceholderNode:
    """Fallback node when no MCP client is configured."""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        trace = list(state.get("execution_trace", []))
        trace.append(
            {
                "node": "mcp_tools",
                "status": "no_mcp_client",
                "detail": "MCP client was not provided to the graph.",
            }
        )
        return {
            "selected_tools": [],
            "tool_results": [
                {
                    "tool": "mcp_placeholder",
                    "success": False,
                    "output": "External MCP tools are not connected in this graph instance.",
                }
            ],
            "execution_trace": trace,
        }


class MCPToolExecutorNode:
    """Dynamically discovers MCP tools, lets the LLM pick needed ones, and executes them."""

    def __init__(
        self,
        llm: ChatGroq,
        mcp_client: MCPToolClient,
        tool_specs: Optional[List[MCPToolSpec]] = None,
    ) -> None:
        self.llm = llm
        self.mcp_client = mcp_client
        self._tool_specs = tool_specs

    def _get_tool_specs(self) -> List[MCPToolSpec]:
        if self._tool_specs is not None:
            return self._tool_specs
        self._tool_specs = self.mcp_client.list_tools()
        return self._tool_specs

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("query", "")
        relevant_docs = state.get("relevant_documents", [])
        trace = list(state.get("execution_trace", []))

        try:
            specs = self._get_tool_specs()
        except Exception as exc:
            logger.exception("Failed to discover MCP tools")
            trace.append({"node": "mcp_tools", "error": f"Tool discovery failed: {exc}"})
            return {
                "selected_tools": [],
                "tool_results": [
                    {
                        "tool": "discovery",
                        "success": False,
                        "output": None,
                        "error": f"Tool discovery failed: {exc}",
                    }
                ],
                "error": str(exc),
                "execution_trace": trace,
            }

        if not specs:
            trace.append({"node": "mcp_tools", "selected_tools": [], "detail": "No tools found"})
            return {
                "selected_tools": [],
                "tool_results": [],
                "execution_trace": trace,
            }

        openai_tools = convert_mcp_tools_to_openai_tools(specs)
        valid_names = {spec.name for spec in specs}

        tool_prompt = query
        if relevant_docs:
            snippets = "\n".join(
                f"- [{d.get('filename', 'doc')}, p.{d.get('page_number', 1)}]: {str(d.get('text', ''))[:300]}"
                for d in relevant_docs[:3]
            )
            tool_prompt = (
                f"User Question: {query}\n\n"
                f"Relevant Internal Document Context:\n{snippets}\n\n"
                "Select any external tool(s) needed to complete the answer."
            )

        llm_with_tools = self.llm.bind_tools(openai_tools)
        ai_message = llm_with_tools.invoke(
            [
                SystemMessage(content=TOOL_SELECTOR_SYSTEM_PROMPT),
                HumanMessage(content=tool_prompt),
            ]
        )

        raw_tool_calls = getattr(ai_message, "tool_calls", None) or []
        selected_tools: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = list(state.get("tool_results", []))

        for call in raw_tool_calls:
            tool_name = str(call.get("name", ""))
            args = call.get("args", {}) or {}
            if not isinstance(args, dict):
                args = {}

            selected_tools.append({"name": tool_name, "arguments": args})

            if tool_name not in valid_names:
                tool_results.append(
                    {
                        "tool": tool_name,
                        "arguments": args,
                        "success": False,
                        "output": None,
                        "error": f"Unknown tool '{tool_name}' not in discovered MCP catalog.",
                    }
                )
                continue

            execution = self.mcp_client.call_tool(tool_name=tool_name, arguments=args)
            tool_results.append(execution)

        trace.append(
            {
                "node": "mcp_tools",
                "discovered_count": len(specs),
                "selected_tools": [t["name"] for t in selected_tools],
                "results_count": len(tool_results),
            }
        )
        return {
            "selected_tools": selected_tools,
            "tool_results": tool_results,
            "execution_trace": trace,
        }


class AnswerGeneratorNode:
    """Synthesizes grounded answers with context compression, memory, and revision support."""

    def __init__(
        self,
        llm: ChatGroq,
        compressor: Optional[ContextCompressor] = None,
    ) -> None:
        self.llm = llm
        self.compressor = compressor or ContextCompressor()

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = state.get("query", "")
        route = state.get("route", "retrieve")
        history = state.get("conversation_history", [])
        relevant_docs = state.get("relevant_documents", [])
        tool_results = state.get("tool_results", [])
        verification_feedback = state.get("verification_feedback", "")
        trace = list(state.get("execution_trace", []))

        history_text = ""
        if history:
            recent = history[-6:]
            history_text = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')[:300]}"
                for m in recent
            )

        if route == "direct_answer":
            prompt = query if not history_text else f"Conversation History:\n{history_text}\n\nUser: {query}"
            response = self.llm.invoke(
                [
                    SystemMessage(
                        content="You are a helpful AI Research Assistant. Respond concisely and clearly."
                    ),
                    HumanMessage(content=prompt),
                ]
            )
            answer_text = str(response.content).strip()
            trace.append({"node": "generate_answer", "mode": "direct_answer"})
            return {
                "final_answer": answer_text,
                "citations": [],
                "verification_status": "not_applicable",
                "execution_trace": trace,
            }

        has_docs = len(relevant_docs) > 0
        successful_tools = [t for t in tool_results if t.get("success")]

        if not has_docs and not successful_tools:
            if route == "mcp_tools" and tool_results:
                errors = "; ".join(
                    str(t.get("error") or t.get("output") or "Tool error")
                    for t in tool_results
                )
                answer_text = (
                    "Sufficient evidence could not be retrieved because external tool "
                    f"execution did not return usable results ({errors})."
                )
            else:
                answer_text = (
                    "Sufficient evidence is unavailable in the available sources to answer "
                    "this question reliably."
                )
            trace.append(
                {
                    "node": "generate_answer",
                    "mode": "insufficient_evidence",
                    "citation_count": 0,
                }
            )
            return {
                "final_answer": answer_text,
                "citations": [],
                "verification_status": "insufficient_evidence",
                "execution_trace": trace,
            }

        compressed_docs = (
            self.compressor.compress(query=query, documents=relevant_docs)
            if has_docs
            else []
        )

        context_sections: List[str] = []
        citations: List[Dict[str, Any]] = []

        if compressed_docs:
            doc_blocks: List[str] = []
            for idx, doc in enumerate(compressed_docs, start=1):
                filename = str(doc.get("filename", "unknown"))
                page_number = int(doc.get("page_number", 1))
                score = float(doc.get("score", 0.0))
                text = str(doc.get("text", ""))
                doc_blocks.append(
                    f'<document_context index="{idx}" source="{filename}" '
                    f'page="{page_number}" score="{score:.4f}">\n'
                    f"{text}\n"
                    f"</document_context>"
                )
                citations.append(
                    {
                        "source_type": "document",
                        "document_id": doc.get("document_id", ""),
                        "filename": filename,
                        "page_number": page_number,
                        "score": score,
                        "excerpt": text[:200] + ("..." if len(text) > 200 else ""),
                    }
                )
            context_sections.append("=== INTERNAL DOCUMENTS ===\n" + "\n\n".join(doc_blocks))

        if successful_tools:
            tool_blocks: List[str] = []
            for idx, item in enumerate(successful_tools, start=1):
                tool_name = str(item.get("tool", "unknown_tool"))
                output_json = json.dumps(item.get("output"), ensure_ascii=False, indent=2)
                tool_blocks.append(
                    f'<tool_context index="{idx}" tool="{tool_name}">\n'
                    f"{output_json}\n"
                    f"</tool_context>"
                )
                citations.append(
                    {
                        "source_type": "mcp_tool",
                        "tool": tool_name,
                        "arguments": item.get("arguments", {}),
                        "excerpt": output_json[:200] + ("..." if len(output_json) > 200 else ""),
                    }
                )
            context_sections.append("=== EXTERNAL MCP TOOL RESULTS ===\n" + "\n\n".join(tool_blocks))

        prompt_parts = [f"User Question:\n{query}"]
        if history_text:
            prompt_parts.append(f"Conversation History:\n{history_text}")
        prompt_parts.extend(context_sections)
        if verification_feedback:
            prompt_parts.append(
                f"Verification Feedback (FIX THESE ISSUES):\n{verification_feedback}"
            )
        prompt_parts.append(
            "Synthesize a clear, well-structured answer grounded strictly in the provided evidence. "
            "Clearly distinguish internal document facts from external tool results, and include citations."
        )

        response = self.llm.invoke(
            [
                SystemMessage(content=ANSWER_GENERATOR_SYSTEM_PROMPT),
                HumanMessage(content="\n\n".join(prompt_parts)),
            ]
        )
        answer_text = str(response.content).strip()

        trace.append(
            {
                "node": "generate_answer",
                "mode": "revised_synthesis" if verification_feedback else "grounded_synthesis",
                "citation_count": len(citations),
            }
        )
        return {
            "final_answer": answer_text,
            "citations": citations,
            "verification_status": "pending",
            "execution_trace": trace,
        }
