"""Embedding generation service.

The application talks to an ``Embedder`` interface so the underlying model can
be swapped without touching retrieval code. Two implementations are provided:

* ``SentenceTransformerEmbedder`` - the production embedder (default
  ``all-MiniLM-L6-v2``). The model is loaded lazily and cached at module level
  so it is never re-loaded per request, and embeddings are L2-normalised to
  match ChromaDB's cosine space.
* ``HashEmbedder`` - a deterministic, dependency-free fallback used for offline
  demos and tests. It is *not* a quality baseline.
"""
from __future__ import annotations

import hashlib
import logging
import math
import threading
from abc import ABC, abstractmethod
from typing import List, Sequence

logger = logging.getLogger(__name__)

# Process-wide cache: one model instance per model name, guarded by a lock so
# concurrent Streamlit / uvicorn threads never load the model twice.
_MODEL_CACHE: dict = {}
_MODEL_LOCK = threading.Lock()


class Embedder(ABC):
    """Turns text into dense vectors. Implementations must be deterministic
    enough for tests and fast enough for a single query."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """Batch-embed a sequence of texts."""

    def embed_query(self, text: str) -> List[float]:
        return self.embed([text])[0]


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class SentenceTransformerEmbedder(Embedder):
    """Lazy-loading wrapper around ``sentence-transformers``.

    The model is fetched/loaded once per process (per model name) and shared by
    every ``SentenceTransformerEmbedder`` instance.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", *, normalize: bool = True):
        self.model_name = model_name
        self.normalize = normalize

    @property
    def dim(self) -> int:
        model = self._model()
        getter = getattr(model, "get_embedding_dimension", None) or \
            getattr(model, "get_sentence_embedding_dimension", None)
        return getter()

    def _model(self):
        with _MODEL_LOCK:
            if self.model_name not in _MODEL_CACHE:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as e:  # pragma: no cover - dependency check
                    raise RuntimeError(
                        "sentence-transformers is not installed. Install requirements.txt "
                        "or set EMBEDDING_BACKEND=hash for an offline fallback.") from e
                logger.info("Loading embedding model %r (this happens once per process).",
                            self.model_name)
                _MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name)
        return _MODEL_CACHE[self.model_name]

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._model()
        vectors = model.encode(list(texts), normalize_embeddings=self.normalize,
                               convert_to_numpy=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]


class HashEmbedder(Embedder):
    """Deterministic offline embedder (hashing bag-of-words).

    Uses the same 384-dim shape as all-MiniLM-L6-v2 purely for convenience; it
    produces *keyword* similarity, not semantic similarity. Used for tests and
    as an explicit offline fallback only.
    """

    dim = 384

    def __init__(self, dim: int = 384, seed: int = 0):
        self._dim = dim
        self._seed = seed

    def _vector(self, text: str) -> List[float]:
        vec = [0.0] * self._dim
        for word in _tokens(text):
            digest = hashlib.blake2b(f"{self._seed}:{word}".encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        return _l2_normalize(vec)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vector(t) for t in texts]


def _tokens(text: str) -> List[str]:
    import re
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2]


def build_embedder(backend: str = "auto", model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    """Factory: ``sentence-transformers`` | ``hash`` | ``auto``.

    ``auto`` prefers sentence-transformers and falls back to the hash embedder
    (with a logged warning) if the model cannot be loaded, keeping the app
    usable offline in mock mode.
    """
    if backend == "hash":
        return HashEmbedder()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    # auto
    try:
        return SentenceTransformerEmbedder(model_name)
    except Exception as e:  # model download/load failure
        logger.warning("SentenceTransformer embedder unavailable (%s); falling back to "
                       "deterministic hash embedder. Semantic quality is reduced.", e)
        return HashEmbedder()
