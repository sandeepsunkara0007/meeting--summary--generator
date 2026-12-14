"""Hallucination guard: every extracted item must quote the transcript; code verifies the quote."""
import re
from difflib import SequenceMatcher
from typing import List, Tuple

from ..domain.schemas import Meeting, Section
from ..domain.sections import SECTIONS
from .dates import resolve_due

_PUNCT = re.compile(r"[^\w\s]")
_VAGUE_OWNERS = {"team", "everyone", "everybody", "all", "tbd", "unknown", "none", "n a", "someone", "we"}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", text.lower())).strip()


def evidence_score(evidence: str, transcript_norm: str) -> float:
    """Share of the quote found as one contiguous span in the transcript (1.0 = verbatim)."""
    e = normalize(evidence or "")
    if not e:
        return 0.0
    if e in transcript_norm:
        return 1.0
    m = SequenceMatcher(None, transcript_norm, e, autojunk=False).find_longest_match(
        0, len(transcript_norm), 0, len(e))
    return m.size / len(e)


def owner_supported(owner: str, transcript_norm: str) -> bool:
    if normalize(owner) in _VAGUE_OWNERS:
        return False
    tokens = [t for t in normalize(owner).split() if len(t) >= 3]
    return bool(tokens) and all(re.search(rf"\b{re.escape(t)}\b", transcript_norm) for t in tokens)


def verify_items(section: Section, items: list, meeting: Meeting, *, drop_ungrounded: bool,
                 threshold: float) -> Tuple[list, List[str]]:
    spec = SECTIONS[section]
    t_norm = normalize(meeting.transcript)
    kept, warnings = [], []
    for it in items:
        label = getattr(it, spec.primary_field)
        score = evidence_score(it.evidence, t_norm)
        if score < threshold:
            if drop_ungrounded:
                warnings.append(f"[{section.value}] Dropped unsupported item ({score:.0%} evidence match): {label!r}")
                continue
            it.grounded = False
            warnings.append(f"[{section.value}] Unverified item flagged ({score:.0%} evidence match): {label!r}")
        if section is Section.ACTION_ITEMS:
            if it.owner and not owner_supported(it.owner, t_norm):
                warnings.append(f"[{section.value}] Owner {it.owner!r} not found in transcript; cleared for {label!r}")
                it.owner = None
            it.due_date_iso = resolve_due(it.due_date, meeting.date)
        kept.append(it)
    return kept, warnings
