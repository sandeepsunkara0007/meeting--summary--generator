import datetime as dt

from meeting_summarizer.memory import MeetingStore
from meeting_summarizer.domain.schemas import ActionItem, AgendaItem, Decision, Meeting


def make_meeting() -> Meeting:
    return Meeting(
        title="Budget review",
        date=dt.date(2026, 12, 7),
        participants=["Priya", "Marcus"],
        transcript="Priya: Let's approve the budget.\nMarcus: I'll send the numbers by Friday.",
        agenda=[AgendaItem(title="Budget", summary="discussed the budget", evidence="budget")],
        decisions=[Decision(decision="approve the budget", evidence="approve the budget")],
        action_items=[ActionItem(task="send the numbers", owner="Marcus", due_date="by Friday",
                                 due_date_iso="2026-12-11", evidence="send the numbers")],
        warnings=["dropped something"],
    )


def test_save_and_get_roundtrip(db_url):
    store = MeetingStore(db_url)
    m = make_meeting()
    store.save(m)
    got = store.get(m.id)
    assert got is not None
    assert got.title == m.title
    assert got.date == m.date
    assert got.transcript == m.transcript
    assert got.participants == ["Priya", "Marcus"]
    assert got.warnings == ["dropped something"]
    assert [t.title for t in got.agenda] == ["Budget"]
    assert [d.decision for d in got.decisions] == ["approve the budget"]
    assert got.action_items[0].owner == "Marcus"
    assert got.action_items[0].due_date_iso == "2026-12-11"


def test_persistence_across_instances(db_url):
    MeetingStore(db_url).save(make_meeting())
    restarted = MeetingStore(db_url)  # simulates an application restart
    assert len(restarted.list()) == 1


def test_save_updates_existing_without_duplicates(db_url):
    store = MeetingStore(db_url)
    m = make_meeting()
    store.save(m)
    m.title = "Budget review v2"
    store.save(m)
    assert len(store.list()) == 1
    assert store.get(m.id).title == "Budget review v2"


def test_timestamps_present(db_url):
    store = MeetingStore(db_url)
    store.save(make_meeting())
    got = store.get(store.list()[0].id)
    assert got.created_at is not None
    assert got.updated_at is not None


def test_list_ordered_by_date(db_url):
    store = MeetingStore(db_url)
    older = make_meeting()
    older.id = "aaaaaaaaaaaa"
    older.date = dt.date(2026, 1, 1)
    newer = make_meeting()
    newer.id = "bbbbbbbbbbbb"
    newer.date = dt.date(2026, 3, 1)
    store.save(newer)
    store.save(older)
    assert [m.id for m in store.list()] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]
