import datetime as dt

from meeting_summarizer.core.lifecycle import (carry_forward_incomplete, dedupe,
                                               refresh_status)
from meeting_summarizer.domain.schemas import ActionItem, Meeting


def _item(task, owner=None, due_iso=None, status="pending", evidence="e"):
    return ActionItem(task=task, owner=owner, due_date_iso=due_iso, status=status,
                      evidence=evidence)


def test_overdue_is_derived_not_assigned():
    past = _item("send report", "Elena", "2026-01-01")
    assert refresh_status(past, dt.date(2026, 1, 5)).status == "overdue"
    done = _item("send report", "Elena", "2026-01-01", status="completed")
    assert refresh_status(done, dt.date(2026, 1, 5)).status == "completed"


def test_carry_forward_skips_completed_and_duplicates():
    past = Meeting(id="p1", title="T", date=dt.date(2026, 1, 1), transcript="x",
                   action_items=[
                       _item("done task", "Sam", status="completed"),
                       _item("open task", "Elena", "2026-01-10"),
                   ])
    current = [_item("open task", "Elena", "2026-01-10")]  # same task -> not carried
    carried = carry_forward_incomplete([past], current)
    assert carried == []


def test_carry_forward_incomplete_tasks():
    past = Meeting(id="p1", title="T", date=dt.date(2026, 1, 1), transcript="x",
                   action_items=[_item("open task", "Elena", "2026-01-10")])
    carried = carry_forward_incomplete([past], [])
    assert [a.task for a in carried] == ["open task"]
    assert carried[0].original_meeting_id == "p1"


def test_carry_forward_dedupes_across_meetings():
    p1 = Meeting(id="p1", title="T", date=dt.date(2026, 1, 1), transcript="x",
                 action_items=[_item("shared task", "Elena")])
    p2 = Meeting(id="p2", title="T", date=dt.date(2026, 1, 8), transcript="x",
                 action_items=[_item("shared task", "Elena")])
    carried = carry_forward_incomplete([p1, p2], [])
    assert len(carried) == 1


def test_dedupe_action_items():
    items = [_item("send report", "Elena"), _item("send report", "Elena")]
    assert len(dedupe(items)) == 1
