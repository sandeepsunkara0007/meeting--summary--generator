"""Application settings, loaded from environment variables / ``.env``."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY") or None)
    model: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "claude-sonnet-5-5"))
    deepseek_api_key: str | None = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY") or None)
    deepseek_model: str = field(default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    deepseek_base_url: str = field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "data")))
    # Relational persistence (SQLAlchemy)
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///data/meetings.db"))
    # Vector persistence (ChromaDB)
    chroma_dir: Path = field(default_factory=lambda: Path(os.getenv("CHROMA_DIR", "data/chroma")))
    # Embeddings
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    embedding_backend: str = field(default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "auto"))
    # Chunking
    chunk_size: int = field(default_factory=lambda: _int("CHUNK_SIZE", 500))
    chunk_overlap: int = field(default_factory=lambda: _int("CHUNK_OVERLAP", 100))
    chunk_unit: str = field(default_factory=lambda: os.getenv("CHUNK_UNIT", "char"))
    # Hallucination controls
    drop_ungrounded: bool = field(default_factory=lambda: _bool("DROP_UNGROUNDED", True))
    grounding_threshold: float = field(default_factory=lambda: _float("GROUNDING_THRESHOLD", 0.85))
    # Hybrid RAG
    rag_top_k: int = field(default_factory=lambda: _int("RAG_TOP_K", 3))
    rag_min_score: float = field(default_factory=lambda: _float("RAG_MIN_SCORE", 0.05))
    bm25_enabled: bool = field(default_factory=lambda: _bool("BM25_ENABLED", True))
    rrf_k: int = field(default_factory=lambda: _int("RRF_K", 60))
    reranker_model: str | None = field(default_factory=lambda: os.getenv("RERANKER_MODEL") or None)
    # Long transcript processing (map-reduce)
    map_reduce_threshold_chars: int = field(default_factory=lambda: _int("MAP_REDUCE_THRESHOLD_CHARS", 12_000))
    # Security / privacy
    pii_mask: bool = field(default_factory=lambda: _bool("PII_MASK", False))
    # Guardrails
    max_transcript_chars: int = field(default_factory=lambda: _int("MAX_TRANSCRIPT_CHARS", 60_000))
