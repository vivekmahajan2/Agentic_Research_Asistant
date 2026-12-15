"""Context compression utility to trim low-signal text while preserving citations."""

import re
from typing import Any, Dict, List, Set

from app.utils.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _tokenize(text: str) -> Set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class ContextCompressor:
    """Extracts the highest-signal sentences per chunk within a character budget."""

    def __init__(self, max_total_chars: int = 6000) -> None:
        self.max_total_chars = max_total_chars

    def compress(
        self,
        query: str,
        documents: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Compress retrieved document chunks while keeping metadata intact."""
        if not documents:
            return []

        total_len = sum(len(str(doc.get("text", ""))) for doc in documents)
        if total_len <= self.max_total_chars:
            return documents

        query_tokens = _tokenize(query)
        per_doc_budget = max(250, self.max_total_chars // len(documents))
        compressed: List[Dict[str, Any]] = []

        for doc in documents:
            text = str(doc.get("text", "")).strip()
            if len(text) <= per_doc_budget:
                compressed.append(doc)
                continue

            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
            if len(sentences) <= 1:
                trimmed = text[:per_doc_budget].rstrip() + "..."
            else:
                scored = []
                for idx, sentence in enumerate(sentences):
                    sent_tokens = _tokenize(sentence)
                    overlap = len(query_tokens & sent_tokens)
                    # Slight bias toward earlier sentences for context continuity
                    score = overlap + (0.1 if idx == 0 else 0.0)
                    scored.append((score, idx, sentence))

                scored.sort(key=lambda item: (-item[0], item[1]))

                selected_indices: List[int] = []
                used_chars = 0
                for _score, idx, sentence in scored:
                    if used_chars + len(sentence) + 1 <= per_doc_budget or not selected_indices:
                        selected_indices.append(idx)
                        used_chars += len(sentence) + 1

                selected_indices.sort()
                trimmed = " ".join(sentences[idx] for idx in selected_indices)

            updated = dict(doc)
            updated["text"] = trimmed
            compressed.append(updated)

        logger.info(
            "Compressed %d chunks from %d to %d chars.",
            len(compressed),
            total_len,
            sum(len(str(d.get("text", ""))) for d in compressed),
        )
        return compressed
