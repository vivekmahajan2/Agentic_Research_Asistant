"""Custom application exceptions and FastAPI exception handlers."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.utils.logging import get_logger

logger = get_logger(__name__)


class AppBaseError(Exception):
    """Base exception for application-level errors."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(message)


class ConfigurationError(AppBaseError):
    """Raised when required configuration or API credentials are missing."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="configuration_error",
        )


class LLMConnectionError(AppBaseError):
    """Raised when communication with the LLM provider fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code="llm_connection_error",
        )


class DocumentProcessingError(AppBaseError):
    """Raised when a document cannot be validated, parsed, or chunked."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="document_processing_error",
        )


class DuplicateDocumentError(AppBaseError):
    """Raised when attempting to ingest a document that already exists."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_409_CONFLICT,
            error_code="duplicate_document_error",
        )


class VectorStoreError(AppBaseError):
    """Raised when reading from or writing to the vector store fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="vector_store_error",
        )


class ResourceNotFoundError(AppBaseError):
    """Raised when a requested document or resource does not exist."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="resource_not_found",
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach custom exception handlers to the FastAPI application."""

    @app.exception_handler(AppBaseError)
    async def handle_app_error(_request: Request, exc: AppBaseError) -> JSONResponse:
        logger.error("Application error [%s]: %s", exc.error_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "detail": exc.message,
            },
        )
