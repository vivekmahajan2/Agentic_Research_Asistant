"""Chat, streaming, agent status, and runtime settings API endpoints."""

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.services.chat_service import (
    AgentStatusSnapshot,
    ChatResponse,
    ChatService,
    RuntimeAgentSettings,
    get_chat_service,
)

router = APIRouter(prefix="/api", tags=["Chat & Agents"])


class ChatMessageInput(BaseModel):
    """Single message entry in conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class ChatOverridesInput(BaseModel):
    """Optional per-request overrides for LLM and retrieval parameters."""

    groq_model: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    retrieval_top_k: Optional[int] = Field(default=None, ge=1, le=20)
    use_hybrid_search: Optional[bool] = None
    max_retrieval_attempts: Optional[int] = Field(default=None, ge=1, le=10)
    max_verification_attempts: Optional[int] = Field(default=None, ge=1, le=5)
    enable_verification: Optional[bool] = None
    enabled_tools: Optional[List[str]] = None


class ChatRequest(BaseModel):
    """Request payload for POST /api/chat and POST /api/chat/stream."""

    query: str = Field(min_length=1, max_length=8000)
    conversation_history: List[ChatMessageInput] = Field(default_factory=list)
    overrides: Optional[ChatOverridesInput] = None


class SettingsUpdateRequest(BaseModel):
    """Request payload for PUT /api/settings."""

    groq_model: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    retrieval_top_k: Optional[int] = Field(default=None, ge=1, le=20)
    use_hybrid_search: Optional[bool] = None
    hybrid_alpha: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_retrieval_attempts: Optional[int] = Field(default=None, ge=1, le=10)
    max_verification_attempts: Optional[int] = Field(default=None, ge=1, le=5)
    enable_verification: Optional[bool] = None
    enabled_tools: Optional[List[str]] = None


@router.post("/chat", response_model=ChatResponse, summary="Execute an agentic RAG query")
async def chat(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Run the full LangGraph workflow and return the final answer with trace & citations."""
    history = [msg.model_dump() for msg in request.conversation_history]
    overrides = request.overrides.model_dump(exclude_none=True) if request.overrides else None
    return chat_service.run_chat(
        query=request.query,
        conversation_history=history,
        overrides=overrides,
    )


@router.post("/chat/stream", summary="Stream agent execution stages and final answer via SSE")
async def chat_stream(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    """Stream Server-Sent Events as LangGraph progresses through each node."""
    history = [msg.model_dump() for msg in request.conversation_history]
    overrides = request.overrides.model_dump(exclude_none=True) if request.overrides else None
    return StreamingResponse(
        chat_service.stream_chat(
            query=request.query,
            conversation_history=history,
            overrides=overrides,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/agents/status",
    response_model=AgentStatusSnapshot,
    summary="Inspect latest agent execution state and discovered MCP tools",
)
async def get_agent_status(
    chat_service: ChatService = Depends(get_chat_service),
) -> AgentStatusSnapshot:
    """Return the latest execution stage, plan, grading, tool calls, and trace."""
    return chat_service.get_status()


@router.get(
    "/settings",
    response_model=RuntimeAgentSettings,
    summary="Get non-sensitive LLM and retrieval settings",
)
async def get_runtime_settings(
    chat_service: ChatService = Depends(get_chat_service),
) -> RuntimeAgentSettings:
    """Return current runtime configuration (secrets are never exposed)."""
    return chat_service.runtime_settings


@router.put(
    "/settings",
    response_model=RuntimeAgentSettings,
    summary="Update runtime LLM and retrieval settings",
)
async def update_runtime_settings(
    request: SettingsUpdateRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> RuntimeAgentSettings:
    """Apply updated non-sensitive parameters for subsequent agent executions."""
    updates: Dict[str, Any] = request.model_dump(exclude_unset=True)
    return chat_service.update_runtime_settings(updates)


@router.get(
    "/models",
    response_model=List[str],
    summary="List active Groq chat models",
)
async def list_models(
    chat_service: ChatService = Depends(get_chat_service),
) -> List[str]:
    """Return active Groq chat model IDs dynamically discovered from Groq API."""
    return chat_service.list_available_models()
