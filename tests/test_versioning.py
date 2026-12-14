from pathlib import Path

from meeting_summarizer.config import Settings
from meeting_summarizer.ingestion import FileSource
from meeting_summarizer.llm import MockLLM
from meeting_summarizer.memory import (ChromaVectorStore, MeetingStore,
                                       PastMeetingRetriever)
from meeting_summarizer.memory.embeddings import HashEmbedder
from meeting_summarizer.core.service import MeetingSummarizer
from meeting_summarizer.domain.schemas import Section

S1 = Path("samples/weekly_sync_2026-12-07.txt")


def make_service(tmp_path):
    store = MeetingStore(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    retriever = PastMeetingRetriever(store, vs, e)
    return MeetingSummarizer(MockLLM(), store, retriever, Settings(embedding_backend="hash"), vs, e)


def test_versions_recorded_for_summarize_edit_and_regen(tmp_path):
    svc = make_service(tmp_path)
    m = svc.summarize(FileSource(S1))
    versions = svc.get_versions(m.id)
    assert versions and versions[-1]["kind"] == "original"
    assert versions[-1]["prompt_version"]
    assert versions[-1]["snapshot"]["action_items"]

    rows = [i.model_dump() for i in m.action_items]
    rows.append({"task": "Book retro room", "owner": "Sam", "due_date": "", "evidence": ""})
    svc.update_section(m, "action_items", rows)
    versions = svc.get_versions(m.id)
    assert any(v["kind"] == "edited" for v in versions)
    assert versions[-1]["changes"]

    svc.regenerate_section(m, Section.ACTION_ITEMS)
    versions = svc.get_versions(m.id)
    assert any(v["kind"] == "regenerated" for v in versions)


def test_regenerate_does_not_touch_other_sections(tmp_path):
    svc = make_service(tmp_path)
    m = svc.summarize(FileSource(S1))
    before = {k: [i.model_dump() for i in getattr(m, k)] for k in ("agenda", "decisions")}
    svc.regenerate_section(m, Section.ACTION_ITEMS, guidance="only Friday deadlines")
    assert {k: [i.model_dump() for i in getattr(m, k)] for k in before} == before


def test_update_action_item_status(tmp_path):
    svc = make_service(tmp_path)
    m = svc.summarize(FileSource(S1))
    svc.update_action_item_status(m, 0, "completed")
    assert m.action_items[0].status == "completed"
    assert m.action_items[0].last_updated is not None
    assert any(v["kind"] == "edited" for v in svc.get_versions(m.id))
