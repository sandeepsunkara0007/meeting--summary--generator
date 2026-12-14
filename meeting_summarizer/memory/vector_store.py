"""ChromaDB-backed vector storage.

Every stored vector carries metadata (meeting id, date, title, chunk index and a
``source`` label) so any retrieved vector can be traced back to its originating
meeting and transcript chunk. Embeddings are always supplied by the application
(never computed inside Chroma), so no default embedding model is downloaded.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

_COLLECTION = "meeting_chunks"


class VectorStore(ABC):
    @abstractmethod
    def add(self, ids: Sequence[str], embeddings: Sequence[Sequence[float]],
            documents: Sequence[str], metadatas: Sequence[Dict[str, Any]]) -> None: ...

    @abstractmethod
    def query(self, embedding: Sequence[float], top_k: int = 5,
              where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def delete(self, meeting_id: str) -> None: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def all_documents(self) -> List[Dict[str, Any]]:
        """Return every stored chunk with its id, document and metadata. Used by
        the keyword (BM25) leg of hybrid retrieval."""


class _NoopEmbeddingFunction:
    """Chroma requires an embedding function at collection creation. We always
    pass explicit vectors, so this must never be called. Implements the full
    Chroma ``EmbeddingFunction`` protocol (statelessly) so it is not treated as
    a legacy config."""

    def __call__(self, input):  # pragma: no cover - defensive
        raise RuntimeError("Chroma should only use application-supplied embeddings")

    def embed_query(self, input):  # pragma: no cover - defensive
        return self.__call__(input)

    def embed_with_retries(self, input, **kwargs):  # pragma: no cover - defensive
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "app-supplied"

    def get_config(self) -> dict:
        return {"type": "app-supplied"}

    @staticmethod
    def build_from_config(config: dict) -> "_NoopEmbeddingFunction":
        return _NoopEmbeddingFunction()

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list:
        return ["cosine", "l2", "ip"]

    @staticmethod
    def validate_config(config: dict) -> None:
        return None

    def validate_config_update(self, old_config: dict, new_config: dict) -> None:
        return None

    def is_legacy(self) -> bool:
        return False


class NullVectorStore(VectorStore):
    """No-op store used when ChromaDB is unavailable: retrieval returns nothing
    so the app can still summarise without historical context."""

    def add(self, ids, embeddings, documents, metadatas) -> None:
        return None

    def query(self, embedding, top_k=5, where=None) -> List[Dict[str, Any]]:
        return []

    def delete(self, meeting_id: str) -> None:
        return None

    def count(self) -> int:
        return 0

    def all_documents(self) -> List[Dict[str, Any]]:
        return []


class ChromaVectorStore(VectorStore):
    def __init__(self, path: str | Path, collection_name: str = _COLLECTION):
        import chromadb  # lazy: keeps the app importable if chromadb is absent
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.path))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=_NoopEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, ids, embeddings, documents, metadatas) -> None:
        if not ids:
            return
        self._collection.add(ids=list(ids), embeddings=list(embeddings),
                             documents=list(documents), metadatas=list(metadatas))

    def query(self, embedding, top_k=5, where=None) -> List[Dict[str, Any]]:
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=min(top_k, self._collection.count()),
            where=where or None,
            include=["metadatas", "documents", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        out: List[Dict[str, Any]] = []
        for i, chunk_id in enumerate(ids):
            meta = metadatas[i] or {}
            # cosine space: distance = 1 - cosine_similarity
            out.append({
                "id": chunk_id,
                "similarity": max(0.0, 1.0 - float(distances[i])),
                "meeting_id": meta.get("meeting_id"),
                "title": meta.get("title"),
                "date": meta.get("date") or None,
                "chunk_index": meta.get("chunk_index"),
                "source": meta.get("source"),
                "document": documents[i],
            })
        return out

    def delete(self, meeting_id: str) -> None:
        self._collection.delete(where={"meeting_id": meeting_id})

    def count(self) -> int:
        return self._collection.count()

    def all_documents(self) -> List[Dict[str, Any]]:
        if self._collection.count() == 0:
            return []
        result = self._collection.get(include=["metadatas", "documents"])
        ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        documents = result.get("documents") or []
        out: List[Dict[str, Any]] = []
        for i, chunk_id in enumerate(ids):
            meta = metadatas[i] or {}
            out.append({
                "id": chunk_id,
                "meeting_id": meta.get("meeting_id"),
                "title": meta.get("title"),
                "date": meta.get("date") or None,
                "date_iso": meta.get("date_iso"),
                "chunk_index": meta.get("chunk_index"),
                "source": meta.get("source"),
                "document": documents[i],
            })
        return out
