"""Health check and LLM connectivity endpoints."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.utils.exceptions import ConfigurationError, LLMConnectionError
from app.utils.logging import get_logger

router = APIRouter(tags=["Health"])
logger = get_logger(__name__)


class HealthResponse(BaseModel):
    """Response model for the basic API health check."""

    status: str
    app_name: str
    environment: str
    version: str
    groq_configured: bool
    groq_model: str
    timestamp: str


class GroqHealthResponse(BaseModel):
    """Response model for live Groq API connectivity verification."""

    status: str
    model: str
    reply: str
    timestamp: str


@router.get("/api/health", response_model=HealthResponse, summary="Check API health")
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service status and non-sensitive configuration metadata."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        version=settings.app_version,
        groq_configured=settings.is_groq_configured,
        groq_model=settings.groq_model,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.get(
    "/api/health/groq",
    response_model=GroqHealthResponse,
    summary="Verify Groq LLM connectivity",
)
async def groq_health_check(
    settings: Settings = Depends(get_settings),
) -> GroqHealthResponse:
    """Send a lightweight test prompt to Groq to verify API connectivity."""
    if not settings.is_groq_configured:
        raise ConfigurationError(
            "GROQ_API_KEY is missing or still set to the placeholder value in backend/.env."
        )

    try:
        llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.0,
            max_tokens=32,
            timeout=settings.groq_timeout_seconds,
            max_retries=1,
        )
        response = await llm.ainvoke(
            [HumanMessage(content="Reply with exactly: GROQ_OK")]
        )
        reply_text = str(response.content).strip()
        logger.info("Groq health check succeeded with model=%s", settings.groq_model)
        return GroqHealthResponse(
            status="connected",
            model=settings.groq_model,
            reply=reply_text,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        logger.exception("Groq health check failed")
        raise LLMConnectionError(f"Failed to connect to Groq API: {exc}") from exc
