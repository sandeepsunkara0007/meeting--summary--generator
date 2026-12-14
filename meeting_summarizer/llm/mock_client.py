"""Offline heuristic extractor: lets the app, tests and demo run with no API key.
NOT a quality baseline - it is rule-based and exists for development/testing."""
import re
from typing import List, Tuple, Type

from ..domain.schemas import (ActionItemRaw, ActionItemsOut, AgendaOut, DecisionRaw,
                              DecisionsOut, TopicRaw)
from .base import LLMClient, T

_LINE = re.compile(r"^\s*(?:\[[\d:]+\]\s*)?([A-Z][\w.'\-]*(?: [A-Z][\w.'\-]*){0,2}):\s*(.+)$")
_DAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_DECISION = re.compile(r"\b(?:we(?:'ve| have)?(?: also)? (?:decided|agreed)|let'?s go with|we'?ll go with|we will go with)\b", re.I)
_ACTION = re.compile(r"\b(?:I'll|I will|I can|can you|could you|please|action item)\b|^[A-Z][a-z]+ will\b", re.I)
_TOPIC = re.compile(r"\b(?:let'?s (?:also )?(?:talk|discuss|start|review|look)|moving on|next topic|status of|update on)\b", re.I)
_DUE = re.compile(rf"\b(?:by|before|on|due)\s+(?:next |this )?(?:{_DAY}|tomorrow|eod|end of (?:the )?(?:day|week))\b"
                  r"|\btomorrow\b|\bend of (?:the )?week\b", re.I)
_OWNER = re.compile(r"^([A-Z][a-z]+)(?:,\s*|\s+)(?:can you|could you|please|will)\b")


def _sentences(transcript: str) -> List[Tuple[str | None, str]]:
    out = []
    for line in transcript.splitlines():
        m = _LINE.match(line)
        speaker, text = (m.group(1), m.group(2)) if m else (None, line.strip())
        out += [(speaker, s.strip()) for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return out


def _clean_title(s: str) -> str:
    s = re.sub(r"^(?:let'?s (?:also )?(?:talk about|discuss|review|start with|look at)|moving on to|next topic,?)\s*", "", s, flags=re.I)
    s = re.sub(r"\s+first\.?$|[.!?]+$", "", s).strip()
    return (s[:1].upper() + s[1:])[:80] or "Discussion"


class MockLLM(LLMClient):
    name = "mock-heuristic"

    def generate_structured(self, *, system: str, user: str, schema: Type[T], schema_name: str) -> T:
        m = re.search(r"<transcript>\n(.*?)\n</transcript>", user, re.S)
        sents = _sentences(m.group(1) if m else "")
        if schema is DecisionsOut:
            return DecisionsOut(items=[DecisionRaw(decision=s, evidence=s) for _, s in sents
                                       if _DECISION.search(s) and not s.endswith("?")])
        if schema is ActionItemsOut:
            items, seen = [], set()
            for speaker, s in sents:
                if not _ACTION.search(s):
                    continue
                om = _OWNER.match(s)
                owner = om.group(1) if om else (speaker if re.search(r"\bI(?:'ll| will| can)\b", s) else None)
                dm = _DUE.search(s)
                due = dm.group(0) if dm else None
                key = (owner, due.lower() if due else None)
                if owner and due and key in seen:
                    continue
                seen.add(key)
                items.append(ActionItemRaw(task=s, owner=owner, due_date=due, evidence=s))
            return ActionItemsOut(items=items)
        topics = [TopicRaw(title=_clean_title(s), summary=s, evidence=s) for _, s in sents if _TOPIC.search(s)]
        if not topics and sents:
            topics = [TopicRaw(title=_clean_title(sents[0][1]), summary=sents[0][1], evidence=sents[0][1])]
        return AgendaOut(items=topics)
