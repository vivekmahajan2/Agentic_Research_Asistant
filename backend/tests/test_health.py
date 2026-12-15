"""Phase 1 tests for health endpoints and configuration handling."""

import asyncio

import httpx

from app.config import Settings, get_settings
from app.main import app


def _request(method: str, path: str) -> httpx.Response:
    """Execute an in-process ASGI HTTP request without binding local sockets."""

    async def _run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.request(method, path)

    return asyncio.run(_run())


def test_health_endpoint_returns_ok() -> None:
    """GET /api/health should return 200 with service metadata."""
    response = _request("GET", "/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "Agentic Research Assistant"
    assert "groq_configured" in payload
    assert "groq_model" in payload
    assert "timestamp" in payload


def test_groq_health_without_key_returns_503() -> None:
    """GET /api/health/groq should fail gracefully when GROQ_API_KEY is unconfigured."""
    app.dependency_overrides[get_settings] = lambda: Settings(groq_api_key="")
    try:
        response = _request("GET", "/api/health/groq")
        assert response.status_code == 503
        payload = response.json()
        assert payload["error"] == "configuration_error"
    finally:
        app.dependency_overrides.clear()
