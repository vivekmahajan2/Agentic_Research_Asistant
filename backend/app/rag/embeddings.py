"""Embedding generation using Sentence Transformers."""

from functools import lru_cache
from typing import TYPE_CHECKING, Any, List

from app.utils.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str) -> Any:
    """Lazily import and cache a SentenceTransformer model instance."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model '%s'...", model_name)
    model = SentenceTransformer(model_name)
    logger.info("Loaded embedding model '%s'.", model_name)
    return model


class EmbeddingService:
    """Generates normalized dense vector embeddings for chunks and queries."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    @property
    def model(self) -> Any:
        """Lazily load the underlying SentenceTransformer model."""
        if self._model is None:
            self._model = _load_sentence_transformer(self.model_name)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate L2-normalized embeddings for a list of document chunks."""
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, query: str) -> List[float]:
        """Generate an L2-normalized embedding for a single search query."""
        vector = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
