import pytest

from meeting_summarizer.ingestion import chunk_transcript

TRANSCRIPT = (
    "Priya: Let's start with the budget review. We need the final numbers.\n"
    "Marcus: I'll send the updated numbers by Friday.\n"
    "Priya: Good. Next we should discuss the launch date.\n"
    "Sam: Marketing needs at least three weeks of notice.\n"
)


def test_chunker_covers_all_content():
    chunks = chunk_transcript(TRANSCRIPT, chunk_size=200, overlap=40)
    assert chunks
    assert [c.index for c in chunks] == list(range(len(chunks)))
    joined = " ".join(c.text for c in chunks)
    assert "budget review" in joined
    assert "launch date" in joined
    assert "three weeks of notice" in joined


def test_chunker_preserves_speaker_labels():
    chunks = chunk_transcript(TRANSCRIPT, chunk_size=130, overlap=20)
    assert any("Marcus:" in c.text for c in chunks)
    assert any("Sam:" in c.text for c in chunks)


def test_chunker_respects_chunk_size():
    chunks = chunk_transcript(TRANSCRIPT, chunk_size=160, overlap=30)
    assert chunks
    for c in chunks:
        assert len(c.text) <= 160, f"chunk too long: {c.text!r}"


def test_chunker_overlap_shares_context():
    chunks = chunk_transcript(TRANSCRIPT, chunk_size=150, overlap=50)
    assert len(chunks) > 1
    # The last sentence of chunk N should appear as the first part of chunk N+1.
    first, second = chunks[0].text, chunks[1].text
    assert first.split()[-1] in second


def test_chunker_empty_and_invalid_args():
    assert chunk_transcript("") == []
    with pytest.raises(ValueError):
        chunk_transcript("hello", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_transcript("hello", chunk_size=100, overlap=100)
