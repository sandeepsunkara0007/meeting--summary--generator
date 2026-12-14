"""Hybrid retrieval over past meetings.

Combines dense semantic search (Sentence Transformers + ChromaDB) with a BM25
keyword leg using Reciprocal Rank Fusion, and optionally reranks the fused
candidates with a cross-encoder. Every result traces back to its source meeting
and chunk, and the current meeting is always excluded so its own chunks can
never be fed back as "historical" context.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..domain.schemas import Meeting
from .bm25 import BM25
from .embeddings import Embedder
from .reranker import Reranker
from .store import MeetingStore
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class ChunkHit:
    chunk_id: str
    meeting_id: str
    title: str
    date: Optional[str]
    chunk_index: Optional[int]
    source: str
    document: str
    dense_similarity: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    relevance: float = 0.0


@dataclass
class PastContext:
    meeting_id: str
    title: str
    date: Optional[str]
    score: float
    text: str
    source: str
    chunk_ids: List[str] = field(default_factory=list)
    relevance: float = 0.0
    dense_similarity: float = 0.0


class PastMeetingRetriever:
    def __init__(self, store: MeetingStore, vector_store: VectorStore, embedder: Embedder,
                 top_k: int = 3, min_score: float = 0.05, rrf_k: int = 60,
                 reranker: Reranker | None = None, bm25_enabled: bool = True):
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.min_score = min_score
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.bm25_enabled = bm25_enabled

    # ---- public API ----
    def retrieve(self, query: str, *, title: str = "", exclude_id: str | None = None,
                 date_from: str | None = None, date_to: str | None = None) -> List[PastContext]:
        if self.vector_store.count() == 0:
            return []
        where: Dict[str, object] = {}
        if exclude_id:
            where["meeting_id"] = {"$ne": exclude_id}
        if date_from or date_to:
            date_filter: Dict[str, int] = {}
            if date_from:
                date_filter["$gte"] = int(date_from.replace("-", ""))
            if date_to:
                date_filter["$lte"] = int(date_to.replace("-", ""))
            where["date_iso"] = date_filter

        query_text = f"{title}\n{query}" if title else query
        dense_hits = self._dense_leg(query_text, where)
        bm25_hits = self._bm25_leg(query_text, exclude_id, date_from, date_to)
        fused = self._rrf_fuse(dense_hits, bm25_hits)
        ranked = self._rerank(query_text, fused)
        return self._group_by_meeting(ranked[: self.top_k * 3])

    # ---- retrieval legs ----
    def _dense_leg(self, query_text: str, where: Dict[str, object]) -> List[ChunkHit]:
        query_vec = self.embedder.embed_query(query_text)
        hits = self.vector_store.query(query_vec, top_k=self.top_k * 5, where=where or None)
        return [ChunkHit(chunk_id=h["id"], meeting_id=h["meeting_id"], title=h["title"],
                         date=h["date"], chunk_index=h["chunk_index"], source=h["source"],
                         document=h["document"], dense_similarity=h["similarity"])
                for h in hits if h["similarity"] >= self.min_score]

    def _bm25_leg(self, query_text: str, exclude_id: str | None, date_from: str | None,
                  date_to: str | None) -> List[ChunkHit]:
        if not self.bm25_enabled:
            return []
        docs = [d for d in self.vector_store.all_documents()
                if self._passes_filter(d, exclude_id, date_from, date_to)]
        if not docs:
            return []
        bm25 = BM25([d["document"] for d in docs])
        hits: List[ChunkHit] = []
        for idx, score in bm25.search(query_text, top_k=self.top_k * 5):
            d = docs[idx]
            hits.append(ChunkHit(chunk_id=d["id"], meeting_id=d["meeting_id"],
                                 title=d["title"], date=d["date"], chunk_index=d["chunk_index"],
                                 source=d["source"], document=d["document"], bm25_score=score))
        return hits

    @staticmethod
    def _passes_filter(doc: Dict[str, object], exclude_id: str | None,
                       date_from: str | None, date_to: str | None) -> bool:
        if exclude_id and doc.get("meeting_id") == exclude_id:
            return False
        date_iso = doc.get("date_iso")
        if date_iso is not None:
            if date_from and date_iso < int(date_from.replace("-", "")):
                return False
            if date_to and date_iso > int(date_to.replace("-", "")):
                return False
        return True

    # ---- fusion + reranking ----
    def _rrf_fuse(self, dense: List[ChunkHit], bm25: List[ChunkHit]) -> List[ChunkHit]:
        """Reciprocal Rank Fusion: a chunk scores 1/(k + rank) in each list it
        appears in; the scores are summed to produce the final ranking."""
        by_id: Dict[str, ChunkHit] = {}
        for rank, hit in enumerate(dense):
            merged = by_id.setdefault(hit.chunk_id, hit)
            merged.rrf_score += 1.0 / (self.rrf_k + rank)
            merged.dense_similarity = hit.dense_similarity
        for rank, hit in enumerate(bm25):
            merged = by_id.setdefault(hit.chunk_id, hit)
            merged.rrf_score += 1.0 / (self.rrf_k + rank)
            merged.bm25_score = hit.bm25_score
        for hit in by_id.values():
            hit.relevance = hit.rrf_score
        return sorted(by_id.values(), key=lambda h: h.relevance, reverse=True)

    def _rerank(self, query_text: str, candidates: List[ChunkHit]) -> List[ChunkHit]:
        if self.reranker is None or not candidates:
            return candidates
        try:
            scores = self.reranker.rerank(query_text, [c.document for c in candidates])
        except Exception as e:
            logger.warning("Reranking failed (%s); using fused score.", e)
            return candidates
        if scores is None:
            return candidates
        for hit, s in zip(candidates, scores):
            hit.relevance = s
        return sorted(candidates, key=lambda h: h.relevance, reverse=True)

    # ---- context assembly ----
    def _group_by_meeting(self, hits: List[ChunkHit]) -> List[PastContext]:
        grouped: Dict[str, List[ChunkHit]] = {}
        order: List[str] = []
        for h in hits:
            if h.meeting_id not in grouped:
                grouped[h.meeting_id] = []
                order.append(h.meeting_id)
            grouped[h.meeting_id].append(h)
        contexts: List[PastContext] = []
        for mid in order:
            meeting = self.store.get(mid)
            if meeting is None:
                continue
            contexts.append(self._build_context(meeting, grouped[mid]))
        return contexts[: self.top_k]

    @staticmethod
    def _build_context(meeting: Meeting, chunks: List[ChunkHit]) -> PastContext:
        excerpts = " … ".join(c.document for c in chunks)
        score = max(c.relevance for c in chunks)
        source = ", ".join(c.source for c in chunks)
        chunk_ids = [c.chunk_id for c in chunks]
        dense = max(c.dense_similarity for c in chunks)
        lines = [f"Meeting '{meeting.title}' ({meeting.date or 'undated'})"]
        lines.append(f"Relevant transcript: {excerpts}")
        if meeting.action_items:
            lines.append("Action items recorded then: " + "; ".join(
                f"{a.task} (owner: {a.owner or '?'}, due: {a.due_date or '?'}, "
                f"status: {a.status})"
                for a in meeting.action_items))
        if meeting.decisions:
            lines.append("Decisions recorded then: " + "; ".join(
                d.decision for d in meeting.decisions))
        return PastContext(meeting.id, meeting.title,
                           meeting.date.isoformat() if meeting.date else None,
                           score, "\n".join(lines), source, chunk_ids, score, dense)

    @staticmethod
    def format_context(ctxs: List[PastContext]) -> str:
        return "\n\n".join(c.text for c in ctxs)
