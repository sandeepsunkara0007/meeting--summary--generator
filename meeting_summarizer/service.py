"""Orchestration: ingestion -> (RAG context) -> per-section LLM extraction -> grounding verification -> store."""
import datetime as dt
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from .config import Settings
from .grounding import verify_items
from .ingestion import TranscriptSource
from .llm import LLMClient, get_llm
from .memory import MeetingStore, PastMeetingRetriever
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .schemas import Meeting, Section
from .sections import SECTIONS


class MeetingSummarizer:
    def __init__(self, llm: LLMClient, store: MeetingStore | None = None,
                 retriever: PastMeetingRetriever | None = None, settings: Settings | None = None):
        self.llm, self.store, self.retriever = llm, store, retriever
        self.settings = settings or Settings()

    @classmethod
    def from_settings(cls, settings: Settings | None = None, provider: str = "auto") -> "MeetingSummarizer":
        s = settings or Settings()
        store = MeetingStore(s.data_dir / "meetings.json")
        retriever = PastMeetingRetriever(store, top_k=s.rag_top_k, min_score=s.rag_min_score)
        return cls(get_llm(s, provider), store, retriever, s)

    # ---- public API ----
    def summarize(self, source: TranscriptSource, *, title: str | None = None, date: dt.date | None = None,
                  use_history: bool = True, save: bool = True) -> Meeting:
        raw = source.load()
        text = raw.text.strip()
        if not text:
            raise ValueError("Transcript is empty")
        warnings = []
        if len(text) > self.settings.max_transcript_chars:
            text = text[: self.settings.max_transcript_chars]
            warnings.append("[input] Transcript truncated to the configured max length.")
        meeting = Meeting(title=title or raw.title or "Untitled meeting", date=date or raw.date,
                          participants=raw.participants, transcript=text, use_history=use_history,
                          model=self.llm.name, warnings=warnings)
        with ThreadPoolExecutor(max_workers=len(SECTIONS)) as pool:
            futures = {sec: pool.submit(self._extract, meeting, sec, None, False) for sec in SECTIONS}
            for sec, fut in futures.items():
                items, warns = fut.result()
                setattr(meeting, sec.value, items)
                meeting.warnings += warns
        self._save(meeting)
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
        return meeting

    def update_section(self, meeting: Meeting, section: Section | str, rows: List[Dict[str, Any]]) -> Meeting:
        """Apply user edits. Unchanged rows keep their provenance; new/changed rows become origin='user'."""
        section = Section(section)
        spec = SECTIONS[section]
        existing = getattr(meeting, section.value)
        result = []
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
                continue  # row deleted/blank
            match = next((e for e in existing if all(getattr(e, f) == clean[f] for f in spec.editable)), None)
            if match is not None:
                result.append(match)
                continue
            item = spec.final_model(**clean, origin="user", grounded=True)
            if section is Section.ACTION_ITEMS:
                from .dates import resolve_due
                item.due_date_iso = resolve_due(item.due_date, meeting.date)
            result.append(item)
        setattr(meeting, section.value, result)
        self._save(meeting)
        return meeting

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

    def _save(self, meeting: Meeting) -> None:
        if self.store:
            self.store.save(meeting)
