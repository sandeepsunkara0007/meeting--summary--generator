"""Data models.

Two layers on purpose:
  * *Raw* models  -> exactly what the LLM is asked to produce (no provenance fields).
  * Final models  -> raw + provenance (`grounded`, `origin`) set by *our code*, never by the LLM.
"""
from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class Section(str, Enum):
    AGENDA = "agenda"
    DECISIONS = "decisions"
    ACTION_ITEMS = "action_items"


# ---------- LLM-facing (raw) ----------
class TopicRaw(BaseModel):
    title: str = Field(description="Short topic title (max ~8 words)")
    summary: str = Field(description="1-2 sentences covering only what was actually said")
    evidence: str = Field(description="Exact contiguous quote (<=200 chars) copied verbatim from the transcript")


class DecisionRaw(BaseModel):
    decision: str = Field(description="What was explicitly agreed/approved/settled")
    rationale: Optional[str] = Field(None, description="Reason given in the transcript; null if none stated")
    evidence: str = Field(description="Exact contiguous quote copied verbatim from the transcript")


class ActionItemRaw(BaseModel):
    task: str = Field(description="The commitment or assignment")
    owner: Optional[str] = Field(None, description="Person explicitly assigned or who volunteered; null if unclear")
    due_date: Optional[str] = Field(None, description="Deadline exactly as phrased in the transcript; null if none")
    evidence: str = Field(description="Exact contiguous quote copied verbatim from the transcript")


class AgendaOut(BaseModel):
    items: List[TopicRaw]


class DecisionsOut(BaseModel):
    items: List[DecisionRaw]


class ActionItemsOut(BaseModel):
    items: List[ActionItemRaw]


# ---------- Final (stored / displayed) ----------
class Provenance(BaseModel):
    grounded: bool = True  # evidence quote verified against transcript by code
    origin: Literal["ai", "user"] = "ai"  # user-edited items survive regeneration


class AgendaItem(TopicRaw, Provenance):
    pass


class Decision(DecisionRaw, Provenance):
    pass


class ActionItem(ActionItemRaw, Provenance):
    due_date_iso: Optional[str] = None  # resolved deterministically by code, null if ambiguous
    # Lifecycle fields — set by code only, never by the LLM.
    status: Literal["pending", "in_progress", "completed", "overdue"] = "pending"
    original_meeting_id: Optional[str] = None  # set when carried forward from a past meeting
    last_updated: Optional[dt.datetime] = None


class Meeting(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    title: str = "Untitled meeting"
    date: Optional[dt.date] = None
    participants: List[str] = []
    transcript: str
    use_history: bool = True
    agenda: List[AgendaItem] = []
    decisions: List[Decision] = []
    action_items: List[ActionItem] = []
    carried_tasks: List[ActionItem] = []  # incomplete tasks carried forward from past meetings
    warnings: List[str] = []
    model: Optional[str] = None
    created_at: dt.datetime = Field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).replace(tzinfo=None))
    updated_at: Optional[dt.datetime] = None
