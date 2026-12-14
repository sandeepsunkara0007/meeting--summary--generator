import math

import pytest

from meeting_summarizer.memory.embeddings import (HashEmbedder, SentenceTransformerEmbedder,
                                                  build_embedder)


def test_hash_embedder_batch_and_normalised():
    e = HashEmbedder()
    out = e.embed(["meeting about launch", "budget discussion"])
    assert len(out) == 2
    assert all(len(v) == HashEmbedder.dim for v in out)
    assert e.embed_query("meeting about launch") == pytest.approx(out[0])
    assert math.isclose(sum(x * x for x in out[0]), 1.0, rel_tol=1e-6)


def test_hash_embedder_deterministic():
    assert HashEmbedder().embed_query("same text") == HashEmbedder().embed_query("same text")


def test_sentence_transformer_lazy_load_batched_and_cached(monkeypatch):
    import meeting_summarizer.memory.embeddings as emb_mod

    loads = {"n": 0}

    class FakeModel:
        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True,
                   show_progress_bar=False):
            return [[1.0, 0.0, 0.0, 0.0]] * len(texts)

    def fake_st(model_name):
        loads["n"] += 1
        return FakeModel()

    monkeypatch.setattr(emb_mod, "_MODEL_CACHE", {})
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", fake_st)

    embedder = emb_mod.SentenceTransformerEmbedder("test-model")
    assert embedder.embed(["a", "b"]) == [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    embedder.embed(["c"])  # must reuse the cached model, not reload
    assert loads["n"] == 1


def test_build_embedder_hash_and_sentence_transformers():
    assert isinstance(build_embedder("hash"), HashEmbedder)
    # Constructing does not download the model; loading is lazy.
    assert isinstance(build_embedder("sentence-transformers", "all-MiniLM-L6-v2"),
                      SentenceTransformerEmbedder)


def test_build_embedder_auto_falls_back_to_hash(monkeypatch):
    import meeting_summarizer.memory.embeddings as emb_mod

    class Boom:
        def __init__(self, model_name):
            raise RuntimeError("model unavailable")

    monkeypatch.setattr(emb_mod, "SentenceTransformerEmbedder", Boom)
    assert isinstance(build_embedder("auto"), HashEmbedder)
