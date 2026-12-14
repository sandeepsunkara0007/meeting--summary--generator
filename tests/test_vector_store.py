from meeting_summarizer.memory import ChromaVectorStore
from meeting_summarizer.memory.embeddings import HashEmbedder


def _metadata(mid, date, index):
    return {"meeting_id": mid, "title": "Sync", "date": date,
            "date_iso": int(date.replace("-", "")) if date else 0,
            "chunk_index": index, "source": f"{mid}:chunk:{index}"}


def test_add_query_and_traceability(tmp_path):
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    docs = ["load test timeout connection pool",
            "launch date marketing notice",
            "vendor contract legal sign-off"]
    metadatas = [_metadata("m1", "2026-12-07", i) for i in range(len(docs))]
    vs.add([f"m1:chunk:{i}" for i in range(3)], e.embed(docs), docs, metadatas)
    assert vs.count() == 3

    res = vs.query(e.embed_query("connection pool timeout"), top_k=1)
    assert res[0]["meeting_id"] == "m1"
    assert res[0]["source"] == "m1:chunk:0"
    assert res[0]["title"] == "Sync"
    assert res[0]["date"] == "2026-12-07"
    assert res[0]["similarity"] > 0.5


def test_metadata_filter_by_meeting_id(tmp_path):
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    doc = "budget review numbers"
    for mid, date in [("m1", "2026-12-07"), ("m2", "2026-12-14")]:
        vs.add([f"{mid}:chunk:0"], e.embed([doc]), [doc], [_metadata(mid, date, 0)])
    res = vs.query(e.embed_query("budget numbers"), top_k=5,
                   where={"meeting_id": {"$ne": "m1"}})
    assert res and all(r["meeting_id"] != "m1" for r in res)


def test_metadata_filter_by_date(tmp_path):
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    doc = "budget review numbers"
    for mid, date in [("m1", "2026-12-07"), ("m2", "2026-12-14")]:
        vs.add([f"{mid}:chunk:0"], e.embed([doc]), [doc], [_metadata(mid, date, 0)])
    res = vs.query(e.embed_query("budget numbers"), top_k=5,
                   where={"date_iso": {"$gte": 20261210}})
    assert res and all(r["date"] >= "2026-12-10" for r in res)


def test_delete_meeting(tmp_path):
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    vs.add(["m1:chunk:0"], e.embed(["some meeting content"]), ["some meeting content"],
           [_metadata("m1", "2026-12-07", 0)])
    vs.delete("m1")
    assert vs.count() == 0


def test_query_on_empty_store(tmp_path):
    vs = ChromaVectorStore(tmp_path / "chroma")
    assert vs.query(HashEmbedder().embed_query("anything"), top_k=5) == []
