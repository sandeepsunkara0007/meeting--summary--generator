import datetime as dt

from meeting_summarizer.memory import (BM25, ChromaVectorStore, MeetingStore,
                                       NullReranker, PastMeetingRetriever)
from meeting_summarizer.memory.embeddings import HashEmbedder
from meeting_summarizer.domain.schemas import Meeting


def test_bm25_ranks_relevant_document_first():
    bm = BM25(["load test timeout connection pool", "marketing launch date",
               "vendor contract legal sign-off"])
    ranked = bm.search("connection pool timeout", top_k=1)
    assert ranked and ranked[0][0] == 0


def test_bm25_returns_nothing_without_overlap():
    bm = BM25(["foo bar baz"])
    assert bm.search("zzz") == []


def _service(tmp_path):
    store = MeetingStore(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    retriever = PastMeetingRetriever(store, vs, e, top_k=3, min_score=0.05,
                                     reranker=NullReranker())
    return store, vs, e, retriever


def _index(vs, e, mid, date, docs):
    vs.add([f"{mid}:chunk:{i}" for i in range(len(docs))], e.embed(docs), docs,
           [{"meeting_id": mid, "title": "Sync", "date": date,
             "date_iso": int(date.replace("-", "")), "chunk_index": i,
             "source": f"{mid}:chunk:{i}"} for i in range(len(docs))])


def test_hybrid_returns_chunk_ids_relevance_and_source(tmp_path):
    store, vs, e, retriever = _service(tmp_path)
    store.save(Meeting(id="m1", title="Sync", date=dt.date(2026, 12, 7),
                       transcript="load test timeout"))
    _index(vs, e, "m1", "2026-12-07",
           ["load test timeout connection pool", "launch date marketing",
            "vendor contract legal"])
    ctxs = retriever.retrieve("connection pool timeout", title="Sync")
    assert ctxs and ctxs[0].meeting_id == "m1"
    assert ctxs[0].chunk_ids
    assert ctxs[0].relevance > 0
    assert ctxs[0].score > 0
    assert ctxs[0].source.startswith("m1:chunk:")


def test_hybrid_excludes_current_meeting(tmp_path):
    store, vs, e, retriever = _service(tmp_path)
    _index(vs, e, "m1", "2026-12-07", ["load test timeout connection pool"])
    assert retriever.retrieve("connection pool", exclude_id="m1") == []


def test_hybrid_date_filter(tmp_path):
    store, vs, e, retriever = _service(tmp_path)
    store.save(Meeting(id="m1", title="Sync", date=dt.date(2026, 12, 7), transcript="budget"))
    store.save(Meeting(id="m2", title="Sync", date=dt.date(2026, 12, 14), transcript="budget"))
    _index(vs, e, "m1", "2026-12-07", ["budget review numbers"])
    _index(vs, e, "m2", "2026-12-14", ["budget review numbers"])
    ctxs = retriever.retrieve("budget numbers", date_from="2026-12-10")
    assert [c.meeting_id for c in ctxs] == ["m2"]


def test_rrf_fusion_surfaces_dense_and_keyword(tmp_path):
    store, vs, e, retriever = _service(tmp_path)
    store.save(Meeting(id="m1", title="Sync", date=dt.date(2026, 12, 7),
                       transcript="load test timeout"))
    _index(vs, e, "m1", "2026-12-07",
           ["load test timeout", "unrelated words here", "another topic"])
    ctxs = retriever.retrieve("load test timeout connection pool")
    assert ctxs, "keyword or dense leg should surface the relevant chunk"
    assert ctxs[0].meeting_id == "m1"
