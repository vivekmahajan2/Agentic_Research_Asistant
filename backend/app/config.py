"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List, Union

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Centralized application settings validated by Pydantic."""

    # Application metadata
    app_name: str = Field(default="Agentic Research Assistant")
    app_env: str = Field(default="development")
    app_version: str = Field(default="0.1.0")
    debug: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    # FastAPI server
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: Union[str, List[str]] = Field(
        default="http://localhost:5173,http://localhost:3000"
    )

    # Groq LLM configuration
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.3-70b-versatile")
    groq_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    groq_max_tokens: int = Field(default=2048, ge=1, le=32768)
    groq_timeout_seconds: int = Field(default=30, ge=1, le=300)

    # RAG & Vector Store configuration
    chroma_persist_dir: str = Field(
        default=str(PROJECT_ROOT / "data" / "chroma_db")
    )
    chroma_collection_name: str = Field(default="research_documents")
    upload_dir: str = Field(default=str(PROJECT_ROOT / "data" / "uploads"))
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    retrieval_top_k: int = Field(default=5, ge=1, le=25)
    max_upload_size_mb: int = Field(default=20, ge=1, le=100)
    use_hybrid_search: bool = Field(default=True)
    hybrid_alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    context_max_chars: int = Field(default=6000, ge=500, le=32000)

    # LangGraph agent configuration
    max_retrieval_attempts: int = Field(default=3, ge=1, le=10)
    max_verification_attempts: int = Field(default=2, ge=1, le=5)
    graph_recursion_limit: int = Field(default=25, ge=5, le=100)

    # MCP & external tool configuration
    mcp_tool_timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0)
    github_token: str = Field(default="")

    # LangSmith monitoring
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="agentic-research-assistant")

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("cors_origins", mode="after")
    @classmethod
    def parse_cors_origins(cls, value: Union[str, List[str]]) -> List[str]:
        """Allow comma-separated CORS origins in .env as well as lists."""
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return [str(origin).strip() for origin in value if str(origin).strip()]

    @property
    def is_groq_configured(self) -> bool:
        """Return True if a non-placeholder Groq API key is present."""
        key = self.groq_api_key.strip()
        return bool(key) and key != "your_groq_api_key_here"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
