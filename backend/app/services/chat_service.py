"""Chat & Agent execution service connecting LangGraph and MCP with FastAPI."""

import asyncio
import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, AsyncGenerator, Dict, List, Optional

from groq import Groq
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from app.agents.graph import build_agent_graph
from app.agents.state import create_initial_state
from app.config import Settings, get_settings
from app.mcp.client import MCPToolClient
from app.mcp.discovery import MCPToolSpec
from app.rag.retriever import HybridRetriever, VectorRetriever
from app.services.document_service import DocumentService, get_document_service
from app.utils.exceptions import ConfigurationError, LLMConnectionError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class RuntimeAgentSettings(BaseModel):
    """Non-sensitive runtime configuration adjustable via the API/Settings UI."""

    groq_model: str
    temperature: float = Field(ge=0.0, le=2.0)
    retrieval_top_k: int = Field(ge=1, le=20)
    use_hybrid_search: bool
    hybrid_alpha: float = Field(ge=0.0, le=1.0)
    max_retrieval_attempts: int = Field(ge=1, le=10)
    max_verification_attempts: int = Field(ge=1, le=5)
    enable_verification: bool = True
    enabled_tools: Optional[List[str]] = None


class ChatResponse(BaseModel):
    """Structured response returned by POST /api/chat."""

    query: str
    answer: str
    route: str
    plan: Dict[str, Any]
    rewritten_query: str
    citations: List[Dict[str, Any]]
    retrieved_documents: List[Dict[str, Any]]
    relevant_documents: List[Dict[str, Any]]
    grading_result: Dict[str, Any]
    selected_tools: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    retrieval_attempts: int
    verification_status: str
    execution_trace: List[Dict[str, Any]]
    model: str


class AgentStatusSnapshot(BaseModel):
    """Latest agent execution snapshot for GET /api/agents/status."""

    status: str
    current_stage: str
    last_query: str
    route: str
    plan: Dict[str, Any]
    rewritten_query: str
    retrieved_documents: List[Dict[str, Any]]
    grading_result: Dict[str, Any]
    selected_tools: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    retrieval_attempts: int
    verification_status: str
    execution_trace: List[Dict[str, Any]]
    discovered_tools: List[Dict[str, Any]]
    updated_at: str


class ChatService:
    """Orchestrates LangGraph agent runs, streaming updates, and runtime settings."""

    def __init__(
        self,
        settings: Settings,
        document_service: DocumentService,
        mcp_client: Optional[MCPToolClient] = None,
    ) -> None:
        self.settings = settings
        self.document_service = document_service
        self.mcp_client = mcp_client or MCPToolClient(
            timeout_seconds=settings.mcp_tool_timeout_seconds
        )
        self.runtime_settings = RuntimeAgentSettings(
            groq_model=settings.groq_model,
            temperature=settings.groq_temperature,
            retrieval_top_k=settings.retrieval_top_k,
            use_hybrid_search=settings.use_hybrid_search,
            hybrid_alpha=settings.hybrid_alpha,
            max_retrieval_attempts=settings.max_retrieval_attempts,
            max_verification_attempts=settings.max_verification_attempts,
            enable_verification=True,
            enabled_tools=None,
        )
        self._discovered_tools_cache: Optional[List[MCPToolSpec]] = None
        self._latest_status = AgentStatusSnapshot(
            status="idle",
            current_stage="idle",
            last_query="",
            route="",
            plan={},
            rewritten_query="",
            retrieved_documents=[],
            grading_result={},
            selected_tools=[],
            tool_results=[],
            retrieval_attempts=0,
            verification_status="pending",
            execution_trace=[],
            discovered_tools=[],
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    def get_discovered_tools(self) -> List[MCPToolSpec]:
        """Discover and cache MCP tools from the server."""
        if self._discovered_tools_cache is None:
            try:
                self._discovered_tools_cache = self.mcp_client.list_tools()
            except Exception as exc:
                logger.warning("Could not discover MCP tools: %s", exc)
                self._discovered_tools_cache = []
        return self._discovered_tools_cache

    def get_filtered_tools(
        self,
        enabled_tools: Optional[List[str]] = None,
    ) -> List[MCPToolSpec]:
        """Return discovered tools filtered by user-configured tool availability."""
        all_tools = self.get_discovered_tools()
        active_filter = enabled_tools if enabled_tools is not None else self.runtime_settings.enabled_tools
        if active_filter is None:
            return all_tools
        allowed = set(active_filter)
        return [t for t in all_tools if t.name in allowed]

    def get_status(self) -> AgentStatusSnapshot:
        """Return the latest agent status snapshot including available tools."""
        tools = [t.model_dump() for t in self.get_discovered_tools()]
        return self._latest_status.model_copy(update={"discovered_tools": tools})

    def update_runtime_settings(
        self,
        updates: Dict[str, Any],
    ) -> RuntimeAgentSettings:
        """Validate and apply non-sensitive runtime configuration updates."""
        merged = self.runtime_settings.model_dump()
        for key, value in updates.items():
            if value is not None and key in merged:
                merged[key] = value
            elif key == "enabled_tools":
                merged[key] = value
        if merged.get("groq_model") == "mixtral-8x7b-32768":
            logger.warning("Replacing decommissioned model 'mixtral-8x7b-32768' with '%s'.", self.settings.groq_model)
            merged["groq_model"] = self.settings.groq_model
        self.runtime_settings = RuntimeAgentSettings(**merged)
        return self.runtime_settings

    def list_available_models(self) -> List[str]:
        """Fetch active chat model IDs from Groq API with safe fallback."""
        fallback = [self.settings.groq_model, "llama-3.1-8b-instant"]
        dedup_fallback = list(dict.fromkeys(m for m in fallback if m))
        if not self.settings.is_groq_configured:
            return dedup_fallback

        try:
            client = Groq(api_key=self.settings.groq_api_key)
            resp = client.models.list()
            models = [
                str(m.id)
                for m in (getattr(resp, "data", None) or [])
                if getattr(m, "active", True)
                and not any(
                    skip in str(m.id).lower()
                    for skip in ("whisper", "tts", "orpheus", "guard", "safeguard")
                )
            ]
            if models:
                if self.settings.groq_model not in models:
                    models.insert(0, self.settings.groq_model)
                return sorted(set(models))
        except Exception as exc:
            logger.warning("Could not fetch Groq models list, using fallback: %s", exc)
        return dedup_fallback

    def _build_graph(self, overrides: Optional[Dict[str, Any]] = None):
        if not self.settings.is_groq_configured:
            raise ConfigurationError(
                "GROQ_API_KEY is missing or still set to the placeholder value in backend/.env."
            )

        effective = self.runtime_settings.model_copy(
            update={k: v for k, v in (overrides or {}).items() if v is not None}
        )

        llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model=effective.groq_model,
            temperature=effective.temperature,
            max_tokens=self.settings.groq_max_tokens,
            timeout=self.settings.groq_timeout_seconds,
            max_retries=2,
        )

        if effective.use_hybrid_search:
            retriever = HybridRetriever(
                embedding_service=self.document_service.embedding_service,
                vector_store=self.document_service.vector_store,
                default_top_k=effective.retrieval_top_k,
                alpha=effective.hybrid_alpha,
            )
        else:
            retriever = VectorRetriever(
                embedding_service=self.document_service.embedding_service,
                vector_store=self.document_service.vector_store,
                default_top_k=effective.retrieval_top_k,
            )

        has_docs = self.document_service.vector_store.count_chunks() > 0
        tools = self.get_filtered_tools(effective.enabled_tools)

        graph = build_agent_graph(
            llm=llm,
            retriever=retriever,
            top_k=effective.retrieval_top_k,
            has_indexed_documents=has_docs,
            mcp_client=self.mcp_client,
            discovered_tools=tools,
            context_max_chars=self.settings.context_max_chars,
            enable_verification=effective.enable_verification,
        )
        return graph, effective

    def _update_snapshot_from_state(
        self,
        query: str,
        state: Dict[str, Any],
        status: str,
        stage: str,
    ) -> None:
        self._latest_status = AgentStatusSnapshot(
            status=status,
            current_stage=stage,
            last_query=query,
            route=str(state.get("route", "")),
            plan=dict(state.get("plan", {})),
            rewritten_query=str(state.get("rewritten_query", "")),
            retrieved_documents=list(state.get("retrieved_documents", [])),
            grading_result=dict(state.get("grading_result", {})),
            selected_tools=list(state.get("selected_tools", [])),
            tool_results=list(state.get("tool_results", [])),
            retrieval_attempts=int(state.get("retrieval_attempts", 0)),
            verification_status=str(state.get("verification_status", "pending")),
            execution_trace=list(state.get("execution_trace", [])),
            discovered_tools=[t.model_dump() for t in self.get_discovered_tools()],
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    def run_chat(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> ChatResponse:
        """Execute the full LangGraph workflow synchronously and return structured output."""
        graph, effective = self._build_graph(overrides=overrides)
        initial_state = create_initial_state(
            query=query,
            conversation_history=conversation_history,
            max_retrieval_attempts=effective.max_retrieval_attempts,
            max_verification_attempts=effective.max_verification_attempts,
        )
        self._update_snapshot_from_state(query, dict(initial_state), "running", "planner")

        try:
            final_state = graph.invoke(
                initial_state,
                config={"recursion_limit": self.settings.graph_recursion_limit},
            )
        except Exception as exc:
            self._update_snapshot_from_state(query, dict(initial_state), "error", "failed")
            logger.exception("Agent graph execution failed")
            raise LLMConnectionError(f"Agent execution failed: {exc}") from exc

        self._update_snapshot_from_state(query, dict(final_state), "completed", "completed")

        return ChatResponse(
            query=query,
            answer=str(final_state.get("final_answer", "")),
            route=str(final_state.get("route", "")),
            plan=dict(final_state.get("plan", {})),
            rewritten_query=str(final_state.get("rewritten_query", query)),
            citations=list(final_state.get("citations", [])),
            retrieved_documents=list(final_state.get("retrieved_documents", [])),
            relevant_documents=list(final_state.get("relevant_documents", [])),
            grading_result=dict(final_state.get("grading_result", {})),
            selected_tools=list(final_state.get("selected_tools", [])),
            tool_results=list(final_state.get("tool_results", [])),
            retrieval_attempts=int(final_state.get("retrieval_attempts", 0)),
            verification_status=str(final_state.get("verification_status", "")),
            execution_trace=list(final_state.get("execution_trace", [])),
            model=effective.groq_model,
        )

    async def stream_chat(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream LangGraph stage updates and final answer as Server-Sent Events (SSE)."""
        graph, effective = self._build_graph(overrides=overrides)
        initial_state = create_initial_state(
            query=query,
            conversation_history=conversation_history,
            max_retrieval_attempts=effective.max_retrieval_attempts,
            max_verification_attempts=effective.max_verification_attempts,
        )
        accumulated: Dict[str, Any] = dict(initial_state)
        self._update_snapshot_from_state(query, accumulated, "running", "planner")

        def _format_sse(event: str, data: Dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        try:
            # Run synchronous LangGraph stream chunks in a worker thread without blocking event loop
            def _collect_updates():
                return list(
                    graph.stream(
                        initial_state,
                        config={"recursion_limit": self.settings.graph_recursion_limit},
                        stream_mode="updates",
                    )
                )

            updates = await asyncio.to_thread(_collect_updates)
            for chunk in updates:
                for node_name, node_output in chunk.items():
                    if isinstance(node_output, dict):
                        accumulated.update(node_output)
                    self._update_snapshot_from_state(query, accumulated, "running", node_name)
                    yield _format_sse(
                        "stage",
                        {
                            "stage": node_name,
                            "route": accumulated.get("route", ""),
                            "retrieval_attempts": accumulated.get("retrieval_attempts", 0),
                            "verification_status": accumulated.get("verification_status", "pending"),
                            "execution_trace": accumulated.get("execution_trace", []),
                        },
                    )

            self._update_snapshot_from_state(query, accumulated, "completed", "completed")
            final_payload = ChatResponse(
                query=query,
                answer=str(accumulated.get("final_answer", "")),
                route=str(accumulated.get("route", "")),
                plan=dict(accumulated.get("plan", {})),
                rewritten_query=str(accumulated.get("rewritten_query", query)),
                citations=list(accumulated.get("citations", [])),
                retrieved_documents=list(accumulated.get("retrieved_documents", [])),
                relevant_documents=list(accumulated.get("relevant_documents", [])),
                grading_result=dict(accumulated.get("grading_result", {})),
                selected_tools=list(accumulated.get("selected_tools", [])),
                tool_results=list(accumulated.get("tool_results", [])),
                retrieval_attempts=int(accumulated.get("retrieval_attempts", 0)),
                verification_status=str(accumulated.get("verification_status", "")),
                execution_trace=list(accumulated.get("execution_trace", [])),
                model=effective.groq_model,
            ).model_dump()
            yield _format_sse("final", final_payload)
        except Exception as exc:
            self._update_snapshot_from_state(query, accumulated, "error", "failed")
            logger.exception("Streaming chat failed")
            yield _format_sse("error", {"detail": str(exc)})


@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    """Provide a cached ChatService singleton for FastAPI dependency injection."""
    return ChatService(
        settings=get_settings(),
        document_service=get_document_service(),
    )
