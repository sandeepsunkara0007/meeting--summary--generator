"""Section registry: adding a new section = adding one entry here."""
from dataclasses import dataclass
from typing import Tuple, Type

from pydantic import BaseModel

from .schemas import (ActionItem, ActionItemsOut, AgendaItem, AgendaOut, Decision,
                      DecisionsOut, Section)


@dataclass(frozen=True)
class SectionSpec:
    key: Section
    label: str
    out_model: Type[BaseModel]
    final_model: Type[BaseModel]
    tool_name: str
    primary_field: str
    columns: Tuple[str, ...]
    editable: Tuple[str, ...]
    instruction: str


SECTIONS = {
    Section.AGENDA: SectionSpec(
        Section.AGENDA, "Agenda / Topics", AgendaOut, AgendaItem, "record_agenda", "title",
        ("title", "summary", "evidence", "grounded", "origin"), ("title", "summary", "evidence"),
        "List the main topics actually discussed, in the order they came up. "
        "Merge duplicates. Do not include small talk.",
    ),
    Section.DECISIONS: SectionSpec(
        Section.DECISIONS, "Key Decisions", DecisionsOut, Decision, "record_decisions", "decision",
        ("decision", "rationale", "evidence", "grounded", "origin"), ("decision", "rationale", "evidence"),
        "List ONLY decisions the group explicitly agreed on. Ideas, proposals, open questions, "
        "or things someone 'thinks' are NOT decisions. If nothing was decided, return an empty list.",
    ),
    Section.ACTION_ITEMS: SectionSpec(
        Section.ACTION_ITEMS, "Action Items", ActionItemsOut, ActionItem, "record_action_items", "task",
        ("task", "owner", "due_date", "due_date_iso", "evidence", "grounded", "origin"),
        ("task", "owner", "due_date", "evidence"),
        "List commitments and explicit assignments. owner = named person only (else null). "
        "due_date = phrase as spoken (else null). Never guess an owner or date.",
    ),
}
