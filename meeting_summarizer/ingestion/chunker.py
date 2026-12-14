"""Configurable transcript chunking.

Splits a transcript into overlapping chunks that respect sentence and speaker
boundaries, so a speaker's name is preserved inside each chunk and no sentence
is silently cut at a chunk boundary.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

_SPEAKER = re.compile(r"^\s*(?:\[[\d:]+\]\s*)?([A-Z][\w.'\-]*(?: [A-Z][\w.'\-]*){0,2}):\s*(.+)$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int
    speaker: Optional[str] = None


def _sentences(text: str) -> List[Tuple[Optional[str], str]]:
    """Return ``(speaker, sentence)`` pairs, keeping the running speaker label
    across continuation lines."""
    units: List[Tuple[Optional[str], str]] = []
    current: Optional[str] = None
    for line in text.splitlines():
        m = _SPEAKER.match(line)
        if m:
            current, body = m.group(1), m.group(2)
        else:
            body = line.strip()
        if not body:
            continue
        for sentence in _SENTENCE_SPLIT.split(body):
            sentence = sentence.strip()
            if sentence:
                units.append((current, sentence))
    return units


def _render(units: List[Tuple[Optional[str], str]]) -> str:
    parts: List[str] = []
    last: Optional[str] = None
    for speaker, sentence in units:
        if speaker and speaker != last:
            parts.append(f"{speaker}: {sentence}")
        else:
            parts.append(sentence)
        last = speaker
    return " ".join(parts)


def chunk_transcript(text: str, chunk_size: int = 500, overlap: int = 100,
                     unit: str = "char") -> List[Chunk]:
    """Split ``text`` into chunks of roughly ``chunk_size`` characters (or
    whitespace tokens when ``unit='token'``) with ``overlap`` units of shared
    context between consecutive chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    if unit not in ("char", "token"):
        raise ValueError("unit must be 'char' or 'token'")

    def measure(rendered: str) -> int:
        return len(rendered) if unit == "char" else len(rendered.split())

    units = _sentences(text)
    if not units:
        return []

    chunks: List[Chunk] = []
    buffer: List[Tuple[Optional[str], str]] = []
    buffer_len = 0
    last_speaker: Optional[str] = None

    def unit_render(speaker: Optional[str], sentence: str) -> str:
        if speaker and (not buffer or speaker != last_speaker):
            return f"{speaker}: {sentence}"
        return sentence

    for speaker, sentence in units:
        rendered = unit_render(speaker, sentence)
        add_len = measure(rendered) + (1 if buffer else 0)
        if buffer and buffer_len + add_len > chunk_size:
            chunks.append(Chunk(text=_render(buffer), index=len(chunks),
                                speaker=buffer[0][0] or last_speaker))
            # Keep a trailing window of the previous chunk for context.
            kept: List[Tuple[Optional[str], str]] = []
            kept_len = 0
            for sp, se in reversed(buffer):
                seg = _render([(sp, se)])
                if kept and kept_len + measure(seg) + 1 > overlap:
                    break
                kept.append((sp, se))
                kept_len += measure(seg) + 1
            kept.reverse()
            buffer, buffer_len = kept, kept_len
            last_speaker = buffer[-1][0] if buffer else None
        buffer.append((speaker, sentence))
        buffer_len += add_len
        last_speaker = speaker

    if buffer:
        chunks.append(Chunk(text=_render(buffer), index=len(chunks),
                            speaker=buffer[0][0] or last_speaker))
    return chunks
