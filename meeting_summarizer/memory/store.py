"""SQLite persistence for meetings (relational layer of the RAG architecture).

Keeps the same 3-method interface as the original JSON store (``save`` /
``get`` / ``list``) so the service, CLI, API and Streamlit UI are unchanged,
while storing meetings, topics, decisions and action items relationally with
created/updated timestamps.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from typing import List, Optional

from sqlalchemy import delete
from sqlalchemy.orm import Session

from ..database import (ActionItemRecord, DecisionRecord, MeetingRecord, SummaryVersion,
                        TopicRecord, create_session_factory, init_db)
from ..domain.schemas import ActionItem, AgendaItem, Decision, Meeting

logger = logging.getLogger(__name__)


def _naive(value: dt.datetime) -> dt.datetime:
    if value.tzinfo is not None:
        return value.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return value


class MeetingStore:
    """SQLAlchemy-backed store. Swap the URL for Postgres by changing
    ``DATABASE_URL``; the interface stays identical."""

    def __init__(self, database_url: str):
        self.database_url = database_url
        self._engine = None
        self._session_factory = None
        self._init()

    def _init(self) -> None:
        self._session_factory = create_session_factory(self.database_url)
        self._engine = self._session_factory.kw["bind"]
        init_db(self._engine)

    def _session(self) -> Session:
        return self._session_factory()

    # ---- public API (unchanged from the JSON store) ----
    def save(self, meeting: Meeting) -> None:
        from ..core.render import render_markdown
        with self._session() as session:
            existing = session.get(MeetingRecord, meeting.id)
            if existing is not None:
                session.delete(existing)
                session.flush()
            record = MeetingRecord(
                id=meeting.id,
                title=meeting.title,
                date=meeting.date,
                transcript=meeting.transcript,
                summary_markdown=render_markdown(meeting),
                participants="\n".join(meeting.participants),
                use_history=meeting.use_history,
                model=meeting.model,
                warnings=json.dumps(meeting.warnings),
                created_at=_naive(meeting.created_at),
                updated_at=_naive(meeting.updated_at or meeting.created_at),
            )
            record.topics = [_topic_row(t) for t in meeting.agenda]
            record.decisions = [_decision_row(d) for d in meeting.decisions]
            record.action_items = [_action_row(a, is_carried=False) for a in meeting.action_items]
            record.action_items += [_action_row(a, is_carried=True) for a in meeting.carried_tasks]
            session.add(record)
            session.commit()
        logger.info("Saved meeting %s to SQLite", meeting.id)

    def get(self, meeting_id: str) -> Optional[Meeting]:
        with self._session() as session:
            record = session.get(MeetingRecord, meeting_id)
            return _meeting_from_record(record) if record else None

    def list(self) -> List[Meeting]:
        with self._session() as session:
            records = session.query(MeetingRecord).all()
            meetings = [_meeting_from_record(r) for r in records]
        return sorted(meetings, key=lambda m: (m.date or m.created_at.date(), m.created_at))

    def delete(self, meeting_id: str) -> None:
        with self._session() as session:
            session.execute(delete(SummaryVersion).where(SummaryVersion.meeting_id == meeting_id))
            record = session.get(MeetingRecord, meeting_id)
            if record is not None:
                session.delete(record)  # ORM cascade removes topics/decisions/action_items
            session.commit()
        logger.info("Deleted meeting %s from SQLite", meeting_id)

    # ---- version history ----
    def record_version(self, meeting_id: str, *, kind: str, section: str | None,
                       model: str | None, prompt_version: str | None,
                       changes: list, snapshot: dict) -> None:
        with self._session() as session:
            last = (session.query(SummaryVersion)
                    .filter(SummaryVersion.meeting_id == meeting_id)
                    .order_by(SummaryVersion.version.desc()).first())
            version = (last.version + 1) if last else 1
            session.add(SummaryVersion(
                meeting_id=meeting_id, version=version, kind=kind, section=section,
                model=model, prompt_version=prompt_version,
                changes=json.dumps(changes, default=str),
                snapshot=json.dumps(snapshot, default=str)))
            session.commit()
        logger.info("Recorded summary version %d for meeting %s (%s)", version, meeting_id, kind)

    def get_versions(self, meeting_id: str) -> List[dict]:
        with self._session() as session:
            rows = (session.query(SummaryVersion)
                    .filter(SummaryVersion.meeting_id == meeting_id)
                    .order_by(SummaryVersion.version).all())
            return [{"version": r.version, "kind": r.kind, "section": r.section,
                     "model": r.model, "prompt_version": r.prompt_version,
                     "changes": json.loads(r.changes or "[]"),
                     "snapshot": json.loads(r.snapshot or "{}"),
                     "created_at": r.created_at.isoformat() if r.created_at else None}
                    for r in rows]


def _topic_row(item: AgendaItem) -> TopicRecord:
    return TopicRecord(title=item.title, summary=item.summary, evidence=item.evidence,
                       grounded=item.grounded, origin=item.origin)


def _decision_row(item: Decision) -> DecisionRecord:
    return DecisionRecord(decision=item.decision, rationale=item.rationale,
                          evidence=item.evidence, grounded=item.grounded, origin=item.origin)


def _action_row(item: ActionItem, is_carried: bool = False) -> ActionItemRecord:
    return ActionItemRecord(task=item.task, owner=item.owner, due_date=item.due_date,
                            due_date_iso=item.due_date_iso, evidence=item.evidence,
                            grounded=item.grounded, origin=item.origin,
                            status=item.status, original_meeting_id=item.original_meeting_id,
                            is_carried=is_carried, last_updated=_naive(item.last_updated)
                            if item.last_updated else None)


def _action_from_record(a: ActionItemRecord) -> ActionItem:
    return ActionItem(task=a.task, owner=a.owner, due_date=a.due_date,
                      due_date_iso=a.due_date_iso, evidence=a.evidence,
                      grounded=a.grounded, origin=a.origin, status=a.status or "pending",
                      original_meeting_id=a.original_meeting_id, last_updated=a.last_updated)


def _meeting_from_record(record: MeetingRecord) -> Meeting:
    current = [a for a in record.action_items if not a.is_carried]
    carried = [a for a in record.action_items if a.is_carried]
    return Meeting(
        id=record.id,
        title=record.title,
        date=record.date,
        participants=[p for p in (record.participants or "").split("\n") if p],
        transcript=record.transcript,
        use_history=record.use_history,
        agenda=[AgendaItem(title=t.title, summary=t.summary, evidence=t.evidence,
                           grounded=t.grounded, origin=t.origin) for t in record.topics],
        decisions=[Decision(decision=d.decision, rationale=d.rationale, evidence=d.evidence,
                            grounded=d.grounded, origin=d.origin) for d in record.decisions],
        action_items=[_action_from_record(a) for a in current],
        carried_tasks=[_action_from_record(a) for a in carried],
        warnings=json.loads(record.warnings or "[]"),
        model=record.model,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )
