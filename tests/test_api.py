from fastapi.testclient import TestClient

from meeting_summarizer.config import Settings
from meeting_summarizer.llm import MockLLM
from meeting_summarizer.memory import (ChromaVectorStore, MeetingStore,
                                       PastMeetingRetriever)
from meeting_summarizer.memory.embeddings import HashEmbedder
from meeting_summarizer.core.service import MeetingSummarizer


def make_service(tmp_path):
    store = MeetingStore(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    retriever = PastMeetingRetriever(store, vs, e)
    return MeetingSummarizer(MockLLM(), store, retriever,
                             Settings(embedding_backend="hash"), vs, e)


TEXT = ("Priya: Let's start with the status of the payments migration.\n"
        "Elena: I'll investigate the pool settings and report back by Friday.\n"
        "Priya: We've decided to move the launch to February 3rd.\n")


def test_api_lifecycle(tmp_path, monkeypatch):
    import meeting_summarizer.api as api
    svc = make_service(tmp_path)
    api.set_svc(svc)
    client = TestClient(api.app)

    r = client.post("/meetings", json={"text": TEXT, "title": "Sync", "use_history": False})
    assert r.status_code == 200
    mid = r.json()["id"]

    assert client.get(f"/meetings/{mid}").status_code == 200
    assert client.get("/meetings").status_code == 200

    # action item status update
    r2 = client.patch(f"/meetings/{mid}/action_items/0", json={"status": "completed"})
    assert r2.status_code == 200
    assert r2.json()["action_items"][0]["status"] == "completed"

    # version history
    r3 = client.get(f"/meetings/{mid}/versions")
    assert r3.status_code == 200 and r3.json()

    # deletion removes from SQLite and Chroma
    r4 = client.delete(f"/meetings/{mid}")
    assert r4.status_code == 200
    assert client.get(f"/meetings/{mid}").status_code == 404
    assert svc.vector_store.count() == 0


def test_api_query_endpoint(tmp_path):
    import meeting_summarizer.api as api
    svc = make_service(tmp_path)
    api.set_svc(svc)
    client = TestClient(api.app)

    # ingest two meetings (the second shares vocabulary with the first)
    m1 = client.post("/meetings", json={"text": TEXT, "title": "Sync",
                                        "use_history": False}).json()
    client.post("/meetings", json={"text": "Priya: Let's review the payments migration status.",
                                   "title": "Sync 2", "use_history": False})

    r = client.get("/search", params={"query": "launch date February"})
    assert r.status_code == 200
    results = r.json()
    assert isinstance(results, list)
    if results:
        assert "meeting_id" in results[0]
        assert "chunk_ids" in results[0]
        assert "relevance" in results[0]

    r2 = client.post("/query", json={"query": "launch date", "exclude_id": m1["id"]})
    assert r2.status_code == 200
    # excluding m1 means none of its chunks should be returned
    assert all(hit["meeting_id"] != m1["id"] for hit in r2.json())


def test_api_evaluation_endpoint(tmp_path, monkeypatch):
    import meeting_summarizer.api as api
    import meeting_summarizer.evaluation as ev
    api.set_svc(make_service(tmp_path))

    class FakeReport:
        aggregate = {"decision_precision": 1.0}
        samples = [{"name": "x", "metrics": {"decision_precision": 1.0},
                    "extracted_decisions": 0, "extracted_action_items": 0}]

    monkeypatch.setattr(ev, "run_evaluation", lambda provider="mock": FakeReport())
    client = TestClient(api.app)
    r = client.get("/evaluation")
    assert r.status_code == 200
    assert r.json()["aggregate"]["decision_precision"] == 1.0
