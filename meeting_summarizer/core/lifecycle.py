"""Action-item lifecycle: status tracking, carry-forward and de-duplication.

Status is a *code* concern — the LLM never sets it. Tasks start ``pending``,
are promoted only by an explicit user/API action, and are *derived* as
``overdue`` when their due date has passed and they are not completed. No task
is ever auto-completed from an ambiguous discussion.
"""
from __future__ import annotations

import datetime as dt
from typing import Iterable, List, Optional, Sequence

from ..domain.schemas import ActionItem, Meeting
from .grounding import normalize

VALID_STATUSES = ("pending", "in_progress", "completed", "overdue")


def is_overdue(item: ActionItem, today: Optional[dt.date] = None) -> bool:
    if item.status == "completed" or not item.due_date_iso:
        return False
    today = today or dt.date.today()
    try:
        return dt.date.fromisoformat(item.due_date_iso) < today
    except ValueError:
        return False


def refresh_status(item: ActionItem, today: Optional[dt.date] = None) -> ActionItem:
    """Mark an item overdue if its deadline has passed (never downgrade completed)."""
    if item.status != "completed" and is_overdue(item, today):
        item.status = "overdue"
    return item


def task_key(item: ActionItem) -> tuple:
    return (normalize(item.task), normalize(item.owner or ""))


def dedupe(items: Iterable[ActionItem]) -> List[ActionItem]:
    """Drop duplicate action items (same normalized task + owner)."""
    seen: set = set()
    out: List[ActionItem] = []
    for item in items:
        key = task_key(item)
        if key in seen or not key[0]:
            continue
        seen.add(key)
        out.append(item)
    return out


def carry_forward_incomplete(past_meetings: Sequence[Meeting],
                             current_items: Sequence[ActionItem],
                             today: Optional[dt.date] = None) -> List[ActionItem]:
    """Return incomplete tasks from previous meetings, newest first, without
    duplicating the current meeting's tasks or each other."""
    current_keys = {task_key(a) for a in current_items}
    carried: List[ActionItem] = []
    seen: set = set()
    ordered = sorted(past_meetings, key=lambda m: m.date or dt.date.min, reverse=True)
    for meeting in ordered:
        for item in meeting.action_items:
            if item.status == "completed":
                continue
            key = task_key(item)
            if key in current_keys or key in seen or not key[0]:
                continue
            seen.add(key)
            copy = item.model_copy(deep=True)
            copy.original_meeting_id = meeting.id
            copy.status = refresh_status(copy, today).status
            copy.origin = "ai"
            copy.last_updated = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
            carried.append(copy)
    return carried
