"""Phase 2 unit and integration tests for Traditional RAG components."""

from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
from pypdf import PdfWriter

from app.rag.chunking import chunk_document
from app.rag.ingestion import clean_text, load_and_extract_document
from app.rag.qa_pipeline import BasicRAGPipeline
from app.rag.retriever import DocumentIngestionPipeline, VectorRetriever
from app.rag.vectorstore import ChromaVectorStore
from app.utils.exceptions import DocumentProcessingError, DuplicateDocumentError


class DeterministicFakeEmbeddings:
    """Lightweight deterministic embedding stub for fast offline unit tests."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> List[float]:
        lowered = query.lower()
        return [
            float(lowered.count("langgraph") + 1),
            float(lowered.count("chromadb") + 1),
            float(lowered.count("groq") + 1),
            float(len(lowered) % 10 + 1),
        ]


class FakeChatModel:
    """Minimal ChatGroq test double verifying prompt context and citation flow."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_messages = None

    def invoke(self, messages):  # noqa: ANN001, ANN201
        self.last_messages = messages
        return SimpleNamespace(content=self.reply)


def test_clean_text_normalizes_whitespace() -> None:
    """clean_text should strip null bytes and collapse excess spaces/newlines."""
    raw = "Hello\x00   world\r\n\r\n\r\nNext\t\tline  "
    assert clean_text(raw) == "Hello world\n\nNext line"


def test_ingest_empty_and_corrupted_files_raise_errors(tmp_path: Path) -> None:
    """Empty TXT, unsupported extensions, and corrupted PDFs should fail cleanly."""
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(DocumentProcessingError):
        load_and_extract_document(empty_txt)

    bad_ext = tmp_path / "notes.docx"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(DocumentProcessingError):
        load_and_extract_document(bad_ext)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf header")
    with pytest.raises(DocumentProcessingError):
        load_and_extract_document(corrupt_pdf)


def test_blank_pdf_raises_document_processing_error(tmp_path: Path) -> None:
    """A valid PDF with zero extractable text should raise DocumentProcessingError."""
    blank_pdf = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with blank_pdf.open("wb") as fh:
        writer.write(fh)

    with pytest.raises(DocumentProcessingError):
        load_and_extract_document(blank_pdf)


def test_chunk_document_preserves_metadata(tmp_path: Path) -> None:
    """chunk_document should preserve document_id, filename, and page_number."""
    txt_file = tmp_path / "guide.txt"
    txt_file.write_text(("LangGraph builds stateful workflows. " * 40).strip(), encoding="utf-8")

    doc = load_and_extract_document(txt_file)
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["document_id"] == doc.document_id
        assert chunk.metadata["filename"] == "guide.txt"
        assert chunk.metadata["page_number"] == 1
        assert chunk.metadata["chunk_index"] == idx


def test_ingestion_retrieval_deduplication_and_deletion(tmp_path: Path) -> None:
    """Full Phase 2 pipeline should ingest, block duplicates, retrieve, and delete."""
    doc_file = tmp_path / "architecture.txt"
    doc_file.write_text(
        "LangGraph orchestrates agentic workflows with conditional edges.\n\n"
        "ChromaDB stores vector embeddings for semantic similarity search.",
        encoding="utf-8",
    )

    embeddings = DeterministicFakeEmbeddings()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_rag")
    ingestion = DocumentIngestionPipeline(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
        chunk_size=300,
        chunk_overlap=50,
    )

    result = ingestion.ingest_file(doc_file)
    assert result.filename == "architecture.txt"
    assert result.chunk_count >= 1
    assert store.count_chunks() == result.chunk_count

    with pytest.raises(DuplicateDocumentError):
        ingestion.ingest_file(doc_file)

    docs = store.list_documents()
    assert len(docs) == 1
    assert docs[0]["document_id"] == result.document_id

    retriever = VectorRetriever(
        embedding_service=embeddings,  # type: ignore[arg-type]
        vector_store=store,
        default_top_k=3,
    )
    hits = retriever.retrieve("Tell me about LangGraph")
    assert len(hits) >= 1
    assert hits[0].filename == "architecture.txt"

    fake_llm = FakeChatModel("LangGraph orchestrates workflows [architecture.txt, p. 1].")
    qa = BasicRAGPipeline(retriever=retriever, llm=fake_llm, model_name="fake-model")  # type: ignore[arg-type]
    qa_response = qa.answer("How does LangGraph work?")

    assert "architecture.txt" in qa_response.answer
    assert len(qa_response.citations) >= 1
    assert "<document_context" in fake_llm.last_messages[1].content

    deleted_chunks = store.delete_document(result.document_id)
    assert deleted_chunks == result.chunk_count
    assert store.count_chunks() == 0
