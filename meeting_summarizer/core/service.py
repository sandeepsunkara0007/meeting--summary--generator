"""Orchestration: ingestion -> (RAG context) -> per-section LLM extraction -> grounding verification -> store."""
import datetime as dt
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from ..config import Settings
from ..domain.schemas import Meeting, Section
from ..domain.sections import SECTIONS
from ..ingestion import TranscriptSource, chunk_transcript
from ..llm import LLMClient, get_llm
from ..memory import (ChromaVectorStore, Embedder, MeetingStore, PastMeetingRetriever,
                      VectorStore, build_embedder, build_reranker)
from .grounding import verify_items
from .lifecycle import VALID_STATUSES, carry_forward_incomplete
from .privacy import mask_transcript
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)


def _dedupe(items: list, section: Section) -> list:
    """Drop duplicate extracted items by their normalised primary field."""
    from .grounding import normalize
    spec = SECTIONS[section]
    seen: set = set()
    out: list = []
    for item in items:
        key = normalize(getattr(item, spec.primary_field))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _build_vector_store(settings: Settings) -> VectorStore:
    """Create the ChromaDB store, falling back to a no-op store if ChromaDB is
    unavailable so the rest of the app (and mock mode) keeps working."""
    try:
        return ChromaVectorStore(settings.chroma_dir)
    except Exception as e:  # e.g. chromadb not installed or dir unwritable
        logger.warning("ChromaDB unavailable (%s); retrieval history is disabled.", e)
        from .memory.vector_store import NullVectorStore
        return NullVectorStore()


class MeetingSummarizer:
    def __init__(self, llm: LLMClient, store: MeetingStore | None = None,
                 retriever: PastMeetingRetriever | None = None, settings: Settings | None = None,
                 vector_store: VectorStore | None = None, embedder: Embedder | None = None):
        self.llm, self.store, self.retriever = llm, store, retriever
        self.vector_store = vector_store
        self.embedder = embedder
        self.settings = settings or Settings()

    @classmethod
    def from_settings(cls, settings: Settings | None = None, provider: str = "auto") -> "MeetingSummarizer":
        s = settings or Settings()
        store = MeetingStore(s.database_url)
        embedder = build_embedder(s.embedding_backend, s.embedding_model)
        vector_store = _build_vector_store(s)
        reranker = build_reranker(s.reranker_model)
        retriever = PastMeetingRetriever(store, vector_store, embedder,
                                         top_k=s.rag_top_k, min_score=s.rag_min_score,
                                         rrf_k=s.rrf_k, reranker=reranker,
                                         bm25_enabled=s.bm25_enabled)
        return cls(get_llm(s, provider), store, retriever, s, vector_store, embedder)

    # ---- public API ----
    def summarize(self, source: TranscriptSource, *, title: str | None = None, date: dt.date | None = None,
                  use_history: bool = True, save: bool = True) -> Meeting:
        raw = source.load()
        text = raw.text.strip()
        if not text:
            raise ValueError("Transcript is empty")
        warnings: List[str] = []
        if len(text) > self.settings.max_transcript_chars:
            text = text[: self.settings.max_transcript_chars]
            warnings.append("[input] Transcript truncated to the configured max length.")
        # PII masking is applied to the text we send to the LLM and verify
        # evidence against; the masked text is what gets stored.
        text = mask_transcript(text, self.settings.pii_mask)
        meeting = Meeting(title=title or raw.title or "Untitled meeting", date=date or raw.date,
                          participants=raw.participants, transcript=text, use_history=use_history,
                          model=self.llm.name, warnings=warnings)
        if len(text) > self.settings.map_reduce_threshold_chars:
            self._extract_map_reduce(meeting)
        else:
            with ThreadPoolExecutor(max_workers=len(SECTIONS)) as pool:
                futures = {sec: pool.submit(self._extract, meeting, sec, None, False) for sec in SECTIONS}
                for sec, fut in futures.items():
                    items, warns = fut.result()
                    setattr(meeting, sec.value, items)
                    meeting.warnings += warns
        # Carry forward incomplete tasks from past meetings (continuity, not LLM work).
        if use_history and self.store is not None:
            past = self.store.list()
            meeting.carried_tasks = carry_forward_incomplete(
                [m for m in past if m.id != meeting.id], meeting.action_items)
        self._save(meeting)
        self._index(meeting)
        self._record_version(meeting, "original", None, ["Initial AI-generated summary"])
        return meeting

    def regenerate_section(self, meeting: Meeting, section: Section | str, guidance: str | None = None,
                           keep_user_items: bool = True) -> Meeting:
        """Re-run ONE section. Other sections are untouched (and passed as read-only context)."""
        section = Section(section)
        items, warns = self._extract(meeting, section, guidance, True)
        kept = [i for i in getattr(meeting, section.value) if keep_user_items and i.origin == "user"]
        setattr(meeting, section.value, kept + items)
        meeting.warnings = [w for w in meeting.warnings if not w.startswith(f"[{section.value}]")] + warns
        self._save(meeting)
        self._record_version(meeting, "regenerated", section.value,
                             [f"Regenerated section {section.value}" + (f" with guidance: {guidance}" if guidance else "")])
        return meeting

    def update_section(self, meeting: Meeting, section: Section | str, rows: List[Dict[str, Any]]) -> Meeting:
        """Apply user edits. Unchanged rows keep their provenance; new/changed rows become origin='user'."""
        section = Section(section)
        spec = SECTIONS[section]
        existing = getattr(meeting, section.value)
        before = [i.model_dump() for i in existing]
        result = []
        changes: List[str] = []
        for row in rows:
            clean = {}
            for f in spec.editable:
                v = row.get(f)
                if isinstance(v, float) and math.isnan(v):
                    v = None
                if isinstance(v, str):
                    v = v.strip() or None
                if v is None and spec.final_model.model_fields[f].is_required():
                    v = ""
                clean[f] = v
            if not clean.get(spec.primary_field):
                changes.append("Removed a row")
                continue  # row deleted/blank
            match = next((e for e in existing if all(getattr(e, f) == clean[f] for f in spec.editable)), None)
            if match is not None:
                result.append(match)
                continue
            item = spec.final_model(**clean, origin="user", grounded=True)
            if section is Section.ACTION_ITEMS:
                from .dates import resolve_due
                item.due_date_iso = resolve_due(item.due_date, meeting.date)
                item.last_updated = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
            result.append(item)
            changes.append(f"Added/edited row: {clean.get(spec.primary_field, '')!r}")
        if not changes:
            changes = ["No net change"]
        setattr(meeting, section.value, result)
        after = [i.model_dump() for i in result]
        if before != after:
            self._save(meeting)
            self._record_version(meeting, "edited", section.value, changes)
        return meeting

    # ---- lifecycle / audit / deletion ----
    def update_action_item_status(self, meeting: Meeting, index: int, status: str) -> Meeting:
        """Set an action item's status explicitly. Never auto-completes."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status {status!r}; use one of {VALID_STATUSES}")
        if not (0 <= index < len(meeting.action_items)):
            raise IndexError("Action item index out of range")
        item = meeting.action_items[index]
        item.status = status
        item.last_updated = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        self._save(meeting)
        self._record_version(meeting, "edited", "action_items",
                             [f"Set action item {item.task!r} status to {status}"])
        return meeting

    def delete_meeting(self, meeting_id: str) -> bool:
        if self.store:
            self.store.delete(meeting_id)
        if self.vector_store:
            self.vector_store.delete(meeting_id)
        return True

    def get_versions(self, meeting_id: str) -> List[Dict[str, Any]]:
        if self.store:
            return self.store.get_versions(meeting_id)
        return []

    # ---- query / retrieval ----
    def search(self, query: str, *, title: str = "", top_k: int | None = None,
               date_from: str | None = None, date_to: str | None = None,
               exclude_id: str | None = None) -> List[Dict[str, Any]]:
        """Hybrid retrieval over past meeting chunks (dense + BM25 + RRF).

        Returns chunk-level results traced back to their source meeting; useful
        as the "ask the archive" entry point behind the query API.
        """
        if self.retriever is None:
            return []
        if top_k is not None:
            self.retriever.top_k = top_k
        ctxs = self.retriever.retrieve(query, title=title, exclude_id=exclude_id,
                                       date_from=date_from, date_to=date_to)
        return [{
            "meeting_id": c.meeting_id,
            "title": c.title,
            "date": c.date,
            "relevance": round(c.relevance, 6),
            "dense_similarity": round(c.dense_similarity, 6),
            "chunk_ids": c.chunk_ids,
            "source": c.source,
            "context": c.text,
        } for c in ctxs]

    # ---- internals ----
    def _history(self, meeting: Meeting) -> str:
        if not (meeting.use_history and self.retriever):
            return ""
        ctxs = self.retriever.retrieve(meeting.transcript, title=meeting.title, exclude_id=meeting.id)
        return self.retriever.format_context(ctxs)

    def _extract(self, meeting: Meeting, section: Section, guidance: Optional[str], with_others: bool):
        spec = SECTIONS[section]
        user = build_user_prompt(section=section, meeting=meeting, past_context=self._history(meeting),
                                 guidance=guidance, include_other_sections=with_others)
        raw = self.llm.generate_structured(system=SYSTEM_PROMPT, user=user,
                                           schema=spec.out_model, schema_name=spec.tool_name)
        items = [spec.final_model(**r.model_dump()) for r in raw.items]
        return verify_items(section, items, meeting, drop_ungrounded=self.settings.drop_ungrounded,
                            threshold=self.settings.grounding_threshold)

    def _extract_map_reduce(self, meeting: Meeting) -> None:
        """Map-reduce extraction for long transcripts.

        Map: each chunk is extracted independently (no history, context is
        preserved via overlapping chunks). Reduce: items are de-duplicated and
        re-verified against the full original transcript so every evidence
        quote still traces back to the source text.
        """
        chunks = chunk_transcript(meeting.transcript, self.settings.chunk_size,
                                  self.settings.chunk_overlap, self.settings.chunk_unit)
        if not chunks:
            return
        collected: Dict[Section, list] = {sec: [] for sec in SECTIONS}
        with ThreadPoolExecutor(max_workers=len(SECTIONS)) as pool:
            futures: Dict[tuple, Any] = {}
            for chunk in chunks:
                chunk_meeting = meeting.model_copy(deep=True)
                chunk_meeting.transcript = chunk.text
                chunk_meeting.use_history = False
                for sec in SECTIONS:
                    futures[(chunk.index, sec)] = pool.submit(self._extract, chunk_meeting, sec, None, False)
            for (_, sec), fut in futures.items():
                items, _warns = fut.result()
                collected[sec] += items
        for sec in SECTIONS:
            items = _dedupe(collected[sec], sec)
            items, warns = verify_items(sec, items, meeting,
                                        drop_ungrounded=self.settings.drop_ungrounded,
                                        threshold=self.settings.grounding_threshold)
            setattr(meeting, sec.value, items)
            meeting.warnings += warns

    def _record_version(self, meeting: Meeting, kind: str, section: str | None, changes: List[str]) -> None:
        if self.store is None:
            return
        try:
            self.store.record_version(meeting.id, kind=kind, section=section,
                                      model=meeting.model, prompt_version=PROMPT_VERSION,
                                      changes=changes, snapshot=self._snapshot(meeting))
        except Exception as e:
            logger.warning("Failed to record summary version for %s: %s", meeting.id, e)

    @staticmethod
    def _snapshot(meeting: Meeting) -> Dict[str, Any]:
        return {
            "title": meeting.title,
            "date": meeting.date.isoformat() if meeting.date else None,
            "agenda": [a.model_dump() for a in meeting.agenda],
            "decisions": [d.model_dump() for d in meeting.decisions],
            "action_items": [a.model_dump() for a in meeting.action_items],
        }

    def _index(self, meeting: Meeting) -> None:
        """Chunk the transcript, embed the chunks and persist them to ChromaDB.

        Indexing happens after the summary is saved so a failure here never
        breaks summarisation; it only disables historical retrieval for this
        meeting.
        """
        if self.vector_store is None or self.embedder is None:
            return
        try:
            chunks = chunk_transcript(meeting.transcript, self.settings.chunk_size,
                                      self.settings.chunk_overlap)
            if not chunks:
                return
            ids = [f"{meeting.id}:chunk:{c.index}" for c in chunks]
            metadatas = [{
                "meeting_id": meeting.id,
                "title": meeting.title,
                "date": meeting.date.isoformat() if meeting.date else "",
                # Sortable integer so ChromaDB's $gte/$lte range filters work.
                "date_iso": int(meeting.date.strftime("%Y%m%d")) if meeting.date else 0,
                "chunk_index": c.index,
                "source": f"{meeting.id}:chunk:{c.index}",
            } for c in chunks]
            embeddings = self.embedder.embed([c.text for c in chunks])
            self.vector_store.add(ids, embeddings, [c.text for c in chunks], metadatas)
        except Exception as e:
            logger.warning("Failed to index meeting %s in the vector store: %s", meeting.id, e)

    def _save(self, meeting: Meeting) -> None:
        if self.store:
            meeting.updated_at = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
            self.store.save(meeting)
