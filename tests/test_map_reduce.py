from meeting_summarizer.config import Settings
from meeting_summarizer.core.grounding import normalize
from meeting_summarizer.core.service import MeetingSummarizer, _dedupe
from meeting_summarizer.domain.schemas import ActionItem, Section
from meeting_summarizer.ingestion import TextSource, chunk_transcript
from meeting_summarizer.llm import MockLLM
from meeting_summarizer.memory import (ChromaVectorStore, MeetingStore,
                                       PastMeetingRetriever)
from meeting_summarizer.memory.embeddings import HashEmbedder


def make_service(tmp_path, threshold):
    store = MeetingStore(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    vs = ChromaVectorStore(tmp_path / "chroma")
    e = HashEmbedder()
    retriever = PastMeetingRetriever(store, vs, e)
    s = Settings(embedding_backend="hash", map_reduce_threshold_chars=threshold)
    return MeetingSummarizer(MockLLM(), store, retriever, s, vs, e)


LONG_TEXT = "\n".join([
    "Meeting: Long Review",
    "Date: 2026-12-07",
    "Attendees: Priya, Marcus, Elena, Sam",
    "Priya: Let's start with the quarterly numbers. Revenue is up but costs are flat.",
    "Marcus: I'll send the updated spreadsheet by Friday.",
    "Priya: Next, the security audit. The scanner found two critical issues.",
    "Elena: I will fix the first issue by Wednesday.",
    "Priya: Good. We've decided to freeze releases until the audit is clean.",
    "Sam: I can draft the customer note tomorrow.",
    "Priya: We also agreed to hire a part-time analyst to help with reporting.",
    "Marcus: I will open the job requisition this week.",
    "Priya: That's everything for today.",
])


def test_map_reduce_extracts_and_evidence_traceable(tmp_path):
    svc = make_service(tmp_path, 200)
    m = svc.summarize(TextSource(LONG_TEXT), use_history=False)
    assert m.decisions and m.action_items
    t_norm = normalize(m.transcript)
    assert all(normalize(d.evidence) in t_norm for d in m.decisions)
    assert all(normalize(a.evidence) in t_norm for a in m.action_items)
    assert all(d.grounded for d in m.decisions)
    assert all(a.grounded for a in m.action_items)


def test_map_reduce_dedupes_repeated_items(tmp_path):
    svc = make_service(tmp_path, 200)
    m = svc.summarize(TextSource(LONG_TEXT), use_history=False)
    # Even with overlapping chunks, no decision/action should be duplicated.
    assert len(m.decisions) == len({normalize(d.decision) for d in m.decisions})
    assert len(m.action_items) == len({normalize(a.task) for a in m.action_items})


def test_dedupe_helper():
    items = [ActionItem(task="send report", evidence="e1"),
             ActionItem(task="send report", evidence="e2")]
    assert len(_dedupe(items, Section.ACTION_ITEMS)) == 1


def test_token_aware_chunking():
    text = "\n".join(f"Priya: sentence number {i} is here now." for i in range(30))
    chunks = chunk_transcript(text, chunk_size=20, overlap=5, unit="token")
    assert chunks
    for c in chunks:
        assert len(c.text.split()) <= 20, f"chunk too long: {c.text!r}"
