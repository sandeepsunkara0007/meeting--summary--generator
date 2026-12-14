"""Optional PII masking before text is sent to an external LLM.

Masking is deterministic and conservative: emails, credit-card-like numbers and
phone numbers are replaced with placeholders. Names are intentionally *not*
masked because speaker labels drive owner extraction and would break grounding.
"""
from __future__ import annotations

import re

_CARD = re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")
_PHONE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-]?)\d{3,4}[\s.-]?\d{4}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")


def mask_pii(text: str) -> str:
    """Replace common PII patterns with stable placeholders."""
    text = _CARD.sub("[CARD]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    return text


def mask_transcript(text: str, enabled: bool = True) -> str:
    return mask_pii(text) if enabled else text
