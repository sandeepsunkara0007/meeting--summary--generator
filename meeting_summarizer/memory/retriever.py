"""RAG over past meetings for continuity.
We index *verified summaries* (not raw transcripts): smaller, cleaner, and already grounded.
Retrieved text is injected as <past_context> and the prompt forbids citing it as evidence."""
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..grounding import normalize
from ..schemas import Meeting
from .store import MeetingStore

Vector = Dict[str, float]


class Embedder(ABC):
    @abstractmethod
    def fit(self, docs: List[str]) -> None: ...

    @abstractmethod
    def embed(self, text: str) -> Vector: ...


class TfidfEmbedder(Embedder):
    """Dependency-free sparse embedder. Replace with a dense embedding model + vector DB at scale."""

    def __init__(self):
        self.idf: Dict[str, float] = {}

    @staticmethod
    def _tok(t: str) -> List[str]:
        return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 2]

    def fit(self, docs: List[str]) -> None:
        df = Counter(w for d in docs for w in set(self._tok(d)))
        n = len(docs)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}

    def embed(self, text: str) -> Vector:
        tf = Counter(self._tok(text))
        v = {w: c * self.idf[w] for w, c in tf.items() if w in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}


def _cos(a: Vector, b: Vector) -> float:
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def meeting_digest(m: Meeting) -> str:
    parts = [m.title]
    parts += [f"{a.title}: {a.summary}" for a in m.agenda]
    parts += [d.decision for d in m.decisions]
    parts += [a.task for a in m.action_items]
    return "\n".join(parts)


@dataclass
class PastContext:
    meeting_id: str
    title: str
    date: Optional[str]
    score: float
    text: str


class PastMeetingRetriever:
    def __init__(self, store: MeetingStore, embedder_factory=TfidfEmbedder, top_k: int = 3, min_score: float = 0.05):
        self.store, self.embedder_factory, self.top_k, self.min_score = store, embedder_factory, top_k, min_score

    def retrieve(self, query: str, *, title: str = "", exclude_id: str | None = None) -> List[PastContext]:
        past = [m for m in self.store.list() if m.id != exclude_id and (m.decisions or m.action_items or m.agenda)]
        if not past:
            return []
        digests = [meeting_digest(m) for m in past]
        emb = self.embedder_factory()
        emb.fit(digests + [query])
        q = emb.embed(f"{title}\n{query}")
        scored = []
        for m, d in zip(past, digests):
            s = _cos(q, emb.embed(d))
            if title and normalize(title) == normalize(m.title):
                s += 0.3  # recurring series bonus
            scored.append((s, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [PastContext(m.id, m.title, m.date.isoformat() if m.date else None, s, self._format(m))
                for s, m in scored[: self.top_k] if s >= self.min_score]

    @staticmethod
    def _format(m: Meeting) -> str:
        lines = [f"Meeting '{m.title}' ({m.date or 'undated'})"]
        if m.decisions:
            lines.append("  Decisions: " + "; ".join(d.decision for d in m.decisions))
        if m.action_items:
            lines.append("  Action items then: " + "; ".join(
                f"{a.task} (owner: {a.owner or '?'}, due: {a.due_date or '?'})" for a in m.action_items))
        return "\n".join(lines)

    @staticmethod
    def format_context(ctxs: List[PastContext]) -> str:
        return "\n\n".join(c.text for c in ctxs)
