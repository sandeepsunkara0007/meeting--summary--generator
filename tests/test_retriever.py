import datetime as dt

from meeting_summarizer.memory import ChromaVectorStore, MeetingStore, PastMeetingRetriever
from meeting_summarizer.memory.embeddings import HashEmbedder
from meeting_summarizer.domain.schemas import ActionItem, Meeting


def _components(tmp_path):
    store = MeetingStore(f"sqlite:///{(tmp_path / 'meetings.db').as_posix()}")
    vs = ChromaVectorStore(tmp_path / "chroma")
    embedder = HashEmbedder()
    retriever = PastMeetingRetriever(store, vs, embedder, top_k=3, min_score=0.05)
    return store, vs, embedder, retriever


def _index(vs, embedder, mid, date, docs):
    vs.add([f"{mid}:chunk:{i}" for i in range(len(docs))],
           embedder.embed(docs), docs,
           [{"meeting_id": mid, "title": "Weekly Sync", "date": date,
             "date_iso": int(date.replace("-", "")) if date else 0,
             "chunk_index": i, "source": f"{mid}:chunk:{i}"} for i in range(len(docs))])


def test_retrieve_related_meeting(tmp_path):
    store, vs, embedder, retriever = _components(tmp_path)
    store.save(Meeting(id="m1", title="Weekly Sync", date=dt.date(2026, 12, 7),
                       transcript="load test timeout connection pool"))
    _index(vs, embedder, "m1", "2026-12-07",
           ["load test timeout connection pool", "launch date marketing"])
    ctxs = retriever.retrieve("connection pool timeout", title="Weekly Sync")
    assert ctxs and ctxs[0].meeting_id == "m1"
    assert ctxs[0].date == "2026-12-07"
    assert ctxs[0].source.startswith("m1:chunk:")
    assert ctxs[0].score > 0


def test_does_not_retrieve_current_meeting(tmp_path):
    store, vs, embedder, retriever = _components(tmp_path)
    _index(vs, embedder, "m1", "2026-12-07", ["load test timeout connection pool"])
    assert retriever.retrieve("connection pool", exclude_id="m1") == []


def test_metadata_date_filter(tmp_path):
    store, vs, embedder, retriever = _components(tmp_path)
    store.save(Meeting(id="m1", title="Weekly Sync", date=dt.date(2026, 12, 7), transcript="budget"))
    store.save(Meeting(id="m2", title="Weekly Sync", date=dt.date(2026, 12, 14), transcript="budget"))
    _index(vs, embedder, "m1", "2026-12-07", ["budget review numbers"])
    _index(vs, embedder, "m2", "2026-12-14", ["budget review numbers"])
    ctxs = retriever.retrieve("budget numbers", date_from="2026-12-10")
    assert [c.meeting_id for c in ctxs] == ["m2"]


def test_empty_results_handled_gracefully(tmp_path):
    store, vs, embedder, retriever = _components(tmp_path)
    _index(vs, embedder, "m1", "2026-12-07", ["totally different topic"])
    # No shared vocabulary -> similarity 0 -> below threshold.
    assert retriever.retrieve("connection pool timeout") == []
    assert retriever.retrieve("anything at all") == []  # still no chunks matching


def test_context_includes_continuity_info(tmp_path):
    store, vs, embedder, retriever = _components(tmp_path)
    m = Meeting(id="m1", title="Weekly Sync", date=dt.date(2026, 12, 7),
                transcript="load test timeout",
                action_items=[ActionItem(task="fix the pool", owner="Elena",
                                         due_date="by Friday", evidence="fix the pool")])
    store.save(m)
    _index(vs, embedder, "m1", "2026-12-07", ["load test timeout connection pool"])
    ctxs = retriever.retrieve("connection pool")
    assert ctxs and "fix the pool" in ctxs[0].text
