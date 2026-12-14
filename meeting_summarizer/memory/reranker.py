"""Optional cross-encoder reranking behind a pluggable interface.

The default ``NullReranker`` is a no-op (results keep their fused score). A
``CrossEncoderReranker`` scores each candidate ``(query, document)`` pair with a
sentence-transformers cross-encoder, which is slower but much more accurate for
final ranking.
"""
from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict = {}
_MODEL_LOCK = threading.Lock()


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, documents: Sequence[str]) -> Optional[List[float]]:
        """Return a relevance score per document, or None to skip reranking."""


class NullReranker(Reranker):
    """No reranking: the fused score is used as-is."""

    def rerank(self, query: str, documents: Sequence[str]) -> Optional[List[float]]:
        return None


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranker (e.g. ``cross-encoder/ms-marco-MiniLM-L-6-v2``).

    Loaded lazily and cached per model name.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

    def _model(self):
        with _MODEL_LOCK:
            if self.model_name not in _MODEL_CACHE:
                from sentence_transformers import CrossEncoder
                logger.info("Loading cross-encoder %r (once per process).", self.model_name)
                _MODEL_CACHE[self.model_name] = CrossEncoder(self.model_name)
        return _MODEL_CACHE[self.model_name]

    def rerank(self, query: str, documents: Sequence[str]) -> Optional[List[float]]:
        if not documents:
            return None
        scores = self._model().predict([(query, d) for d in documents])
        return [float(s) for s in scores]


def build_reranker(model_name: str | None) -> Reranker:
    if not model_name:
        return NullReranker()
    try:
        return CrossEncoderReranker(model_name)
    except Exception as e:  # model download/load failure
        logger.warning("Cross-encoder %r unavailable (%s); reranking disabled.", model_name, e)
        return NullReranker()
