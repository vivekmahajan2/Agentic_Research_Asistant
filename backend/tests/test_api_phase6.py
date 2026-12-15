"""Phase 6 tests for FastAPI REST endpoints (documents, chat, stream, status, settings)."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

import httpx

from app.agents.planner import ExecutionPlan
from app.agents.verifier import VerificationReport
from app.config import Settings
from app.main import app
from app.mcp.client import MCPToolClient
from app.rag.grader import ChunkGrade
from app.rag.vectorstore import ChromaVectorStore
from app.services.chat_service import ChatService, get_chat_service
from app.services.document_service import DocumentService, get_document_service
from mcp_server.server import mcp as mcp_server_instance


class APIFakeEmbeddings:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        return [float(len(query) % 7 + 1), 1.0, 0.5]


class APIFakeChatGroq:
    def __init__(self, **_kwargs: Any) -> None:
        pass

    def with_structured_output(self, schema: type):  # noqa: ANN201
        class _Runner:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                if schema is ExecutionPlan:
                    return ExecutionPlan(
                        intent="Answer from KB",
                        route="retrieve",
                        needs_retrieval=True,
                        needs_tools=False,
                        recommended_top_k=3,
                        reasoning="Local document question",
                    )
                if schema is ChunkGrade:
                    return ChunkGrade(binary_score="yes", reason="Matches query")
                if schema is VerificationReport:
                    return VerificationReport(
                        is_grounded=True,
                        citation_accurate=True,
                        unsupported_claims=[],
                        verdict="pass",
                        reasoning="Supported by uploaded notes",
                    )
                raise ValueError(schema)

        return _Runner()

    def bind_tools(self, _tools: List[dict]):  # noqa: ANN201
        class _Bound:
            def invoke(self, _messages):  # noqa: ANN001, ANN201
                return SimpleNamespace(content="", tool_calls=[])

        return _Bound()

    def invoke(self, _messages):  # noqa: ANN001, ANN201
        return SimpleNamespace(
            content="LangGraph routes queries dynamically [guide.txt, p. 1]."
        )


async def _asgi_request(method: str, path: str, **kwargs: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(method, path, **kwargs)


def test_documents_upload_list_delete_and_chat_flow(tmp_path: Path) -> None:
    """Verify full document lifecycle, chat, SSE streaming, status, and settings endpoints."""
    settings = Settings(
        groq_api_key="gsk_test_dummy_key",
        chroma_persist_dir=str(tmp_path / "chroma"),
        upload_dir=str(tmp_path / "uploads"),
    )
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="api_test")
    doc_service = DocumentService(
        settings=settings,
        embedding_service=APIFakeEmbeddings(),  # type: ignore[arg-type]
        vector_store=store,
    )
    chat_service = ChatService(
        settings=settings,
        document_service=doc_service,
        mcp_client=MCPToolClient(server_target=mcp_server_instance),
    )

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_chat_service] = lambda: chat_service

    try:
        # 1. Upload valid TXT document
        upload_res = asyncio.run(
            _asgi_request(
                "POST",
                "/api/documents/upload",
                files={"file": ("guide.txt", b"LangGraph routes queries dynamically.", "text/plain")},
            )
        )
        assert upload_res.status_code == 201
        doc_id = upload_res.json()["document_id"]

        # 2. Reject duplicate upload with 409
        dup_res = asyncio.run(
            _asgi_request(
                "POST",
                "/api/documents/upload",
                files={"file": ("guide.txt", b"LangGraph routes queries dynamically.", "text/plain")},
            )
        )
        assert dup_res.status_code == 409

        # 3. Reject unsupported extension with 400
        bad_res = asyncio.run(
            _asgi_request(
                "POST",
                "/api/documents/upload",
                files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
            )
        )
        assert bad_res.status_code == 400

        # 4. List documents
        list_res = asyncio.run(_asgi_request("GET", "/api/documents"))
        assert list_res.status_code == 200
        assert list_res.json()["total"] == 1

        # 5. Chat endpoint + SSE stream + status
        with patch("app.services.chat_service.ChatGroq", APIFakeChatGroq):
            chat_res = asyncio.run(
                _asgi_request(
                    "POST",
                    "/api/chat",
                    json={"query": "How does LangGraph route queries?", "conversation_history": []},
                )
            )
            assert chat_res.status_code == 200
            chat_data = chat_res.json()
            assert "guide.txt" in chat_data["answer"]
            assert chat_data["verification_status"] == "passed"

            stream_res = asyncio.run(
                _asgi_request(
                    "POST",
                    "/api/chat/stream",
                    json={"query": "How does LangGraph route queries?", "conversation_history": []},
                )
            )
            assert stream_res.status_code == 200
            assert "event: stage" in stream_res.text
            assert "event: final" in stream_res.text

        # 6. Agent status
        status_res = asyncio.run(_asgi_request("GET", "/api/agents/status"))
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "completed"
        assert len(status_res.json()["discovered_tools"]) == 4

        # 7. Settings get/put (never leaks secret keys)
        settings_res = asyncio.run(_asgi_request("GET", "/api/settings"))
        assert settings_res.status_code == 200
        assert "groq_api_key" not in settings_res.json()

        put_res = asyncio.run(
            _asgi_request("PUT", "/api/settings", json={"retrieval_top_k": 7, "temperature": 0.2})
        )
        assert put_res.status_code == 200
        assert put_res.json()["retrieval_top_k"] == 7

        decomm_res = asyncio.run(
            _asgi_request("PUT", "/api/settings", json={"groq_model": "mixtral-8x7b-32768"})
        )
        assert decomm_res.status_code == 200
        assert decomm_res.json()["groq_model"] == "llama-3.3-70b-versatile"

        models_res = asyncio.run(_asgi_request("GET", "/api/models"))
        assert models_res.status_code == 200
        assert "llama-3.3-70b-versatile" in models_res.json()
        assert "mixtral-8x7b-32768" not in models_res.json()

        # 8. Delete document and verify 404 on missing delete
        del_res = asyncio.run(_asgi_request("DELETE", f"/api/documents/{doc_id}"))
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        missing_del = asyncio.run(_asgi_request("DELETE", "/api/documents/doc_missing"))
        assert missing_del.status_code == 404
    finally:
        app.dependency_overrides.clear()
