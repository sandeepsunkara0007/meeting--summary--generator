"""FastAPI wrapper: `uvicorn meeting_summarizer.api:app --reload`"""
import datetime as dt
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .ingestion import TextSource
from .schemas import Meeting, Section
from .service import MeetingSummarizer

app = FastAPI(title="Smart Meeting Summary Generator")
_svc: MeetingSummarizer | None = None


def svc() -> MeetingSummarizer:
    global _svc
    if _svc is None:
        _svc = MeetingSummarizer.from_settings()
    return _svc


class SummarizeRequest(BaseModel):
    text: str
    title: Optional[str] = None
    date: Optional[dt.date] = None
    use_history: bool = True


class RegenerateRequest(BaseModel):
    guidance: Optional[str] = None
    keep_user_items: bool = True


def _get(meeting_id: str) -> Meeting:
    m = svc().store.get(meeting_id)
    if not m:
        raise HTTPException(404, "Meeting not found")
    return m


@app.post("/meetings", response_model=Meeting)
def create(req: SummarizeRequest):
    try:
        return svc().summarize(TextSource(req.text), title=req.title, date=req.date, use_history=req.use_history)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/meetings", response_model=List[Meeting])
def list_meetings():
    return svc().store.list()


@app.get("/meetings/{meeting_id}", response_model=Meeting)
def get_meeting(meeting_id: str):
    return _get(meeting_id)


@app.post("/meetings/{meeting_id}/sections/{section}/regenerate", response_model=Meeting)
def regenerate(meeting_id: str, section: Section, req: RegenerateRequest):
    return svc().regenerate_section(_get(meeting_id), section, req.guidance, req.keep_user_items)


@app.put("/meetings/{meeting_id}/sections/{section}", response_model=Meeting)
def edit_section(meeting_id: str, section: Section, rows: List[Dict[str, Any]]):
    return svc().update_section(_get(meeting_id), section, rows)
