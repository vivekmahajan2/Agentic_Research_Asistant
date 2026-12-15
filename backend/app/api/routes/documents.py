"""Document management REST API endpoints."""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, UploadFile, status
from pydantic import BaseModel

from app.rag.retriever import IngestionResult
from app.services.document_service import DocumentService, get_document_service

router = APIRouter(prefix="/api/documents", tags=["Documents"])


class DocumentListResponse(BaseModel):
    """Response model for listing indexed documents."""

    documents: List[Dict[str, Any]]
    total: int
    total_chunks: int


class DocumentDeleteResponse(BaseModel):
    """Response model for deleting an indexed document."""

    deleted: bool
    document_id: str
    deleted_chunks: int


@router.post(
    "/upload",
    response_model=IngestionResult,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF or TXT document",
)
async def upload_document(
    file: UploadFile = File(...),
    document_service: DocumentService = Depends(get_document_service),
) -> IngestionResult:
    """Validate, extract, chunk, embed, and store an uploaded document in ChromaDB."""
    content = await file.read()
    return document_service.upload_document(
        filename=file.filename or "",
        content=content,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded and indexed documents",
)
async def list_documents(
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Return metadata for all documents currently indexed in the knowledge base."""
    data = document_service.list_documents()
    return DocumentListResponse(**data)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete an indexed document by ID",
)
async def delete_document(
    document_id: str,
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Remove all chunks associated with document_id from ChromaDB."""
    data = document_service.delete_document(document_id)
    return DocumentDeleteResponse(**data)
