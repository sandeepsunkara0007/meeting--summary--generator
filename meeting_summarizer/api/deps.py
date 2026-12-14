"""Shared dependencies: a lazily-created, overridable service instance."""
from __future__ import annotations

from fastapi import HTTPException

from ..core.service import MeetingSummarizer
from ..domain.schemas import Meeting

_svc: MeetingSummarizer | None = None


def svc() -> MeetingSummarizer:
    global _svc
    if _svc is None:
        _svc = MeetingSummarizer.from_settings()
    return _svc


def set_svc(instance: MeetingSummarizer) -> None:
    """Inject a service instance (used by tests)."""
    global _svc
    _svc = instance


def get_meeting(meeting_id: str) -> Meeting:
    m = svc().store.get(meeting_id)
    if not m:
        raise HTTPException(404, "Meeting not found")
    return m
