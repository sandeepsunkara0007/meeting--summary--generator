"""Deterministic due-date resolution. The LLM never computes dates; ambiguous phrases stay null."""
import datetime as dt
import re
from typing import Optional

_DAYS = {d: i for i, d in enumerate(
    ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])}


def resolve_due(phrase: Optional[str], meeting_date: Optional[dt.date]) -> Optional[str]:
    if not phrase:
        return None
    p = re.sub(r"^(by|before|on|due|until)\s+", "", phrase.lower().strip()).rstrip(".,;")
    iso = re.search(r"\d{4}-\d{2}-\d{2}", p)
    if iso:
        try:
            return dt.date.fromisoformat(iso.group(0)).isoformat()
        except ValueError:
            return None
    if meeting_date is None:
        return None
    if p in {"today", "eod", "end of day", "end of the day"}:
        return meeting_date.isoformat()
    if p == "tomorrow":
        return (meeting_date + dt.timedelta(days=1)).isoformat()
    if p in {"end of week", "end of the week", "eow"}:
        return (meeting_date + dt.timedelta(days=(4 - meeting_date.weekday()) % 7)).isoformat()
    m = re.fullmatch(r"(?:this |next |coming )?([a-z]+)", p)
    if m and m.group(1) in _DAYS:
        ahead = (_DAYS[m.group(1)] - meeting_date.weekday()) % 7 or 7
        return (meeting_date + dt.timedelta(days=ahead)).isoformat()
    return None  # "next sprint", "soon", "ASAP" -> do not guess
