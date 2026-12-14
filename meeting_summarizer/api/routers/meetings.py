"""Meeting ingestion, listing, retrieval, editing, deletion and version history."""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...domain.schemas import Meeting, Section
from ...ingestion import TextSource
from ..deps import get_meeting as fetch_meeting, svc

router = APIRouter()


class SummarizeRequest(BaseModel):
    text: str
    title: Optional[str] = None
    date: Optional[dt.date] = None
    use_history: bool = True


class RegenerateRequest(BaseModel):
    guidance: Optional[str] = None
    keep_user_items: bool = True


class StatusRequest(BaseModel):
    status: str


@router.post("/meetings", response_model=Meeting)
def create(req: SummarizeRequest):
    try:
        return svc().summarize(TextSource(req.text), title=req.title, date=req.date,
                               use_history=req.use_history)
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.get("/meetings", response_model=List[Meeting])
def list_meetings():
    return svc().store.list()


@router.get("/meetings/{meeting_id}", response_model=Meeting)
def get_meeting(meeting_id: str):
    return fetch_meeting(meeting_id)


@router.delete("/meetings/{meeting_id}")
def delete_meeting(meeting_id: str):
    fetch_meeting(meeting_id)
    svc().delete_meeting(meeting_id)
    return {"deleted": meeting_id}


@router.get("/meetings/{meeting_id}/versions")
def get_versions(meeting_id: str):
    fetch_meeting(meeting_id)
    return svc().get_versions(meeting_id)


@router.patch("/meetings/{meeting_id}/action_items/{index}", response_model=Meeting)
def update_action_item_status(meeting_id: str, index: int, req: StatusRequest):
    meeting = fetch_meeting(meeting_id)
    try:
        return svc().update_action_item_status(meeting, index, req.status)
    except (ValueError, IndexError) as e:
        raise HTTPException(422, str(e))


@router.post("/meetings/{meeting_id}/sections/{section}/regenerate", response_model=Meeting)
def regenerate(meeting_id: str, section: Section, req: RegenerateRequest):
    return svc().regenerate_section(fetch_meeting(meeting_id), section, req.guidance,
                                    req.keep_user_items)


@router.put("/meetings/{meeting_id}/sections/{section}", response_model=Meeting)
def edit_section(meeting_id: str, section: Section, rows: List[Dict[str, Any]]):
    return svc().update_section(fetch_meeting(meeting_id), section, rows)
