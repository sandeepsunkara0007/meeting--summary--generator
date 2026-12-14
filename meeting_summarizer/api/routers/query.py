"""Hybrid retrieval query endpoints (ask the meeting archive)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel

from ..deps import svc

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    title: Optional[str] = None
    top_k: Optional[int] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    exclude_id: Optional[str] = None


@router.post("/query")
def query(req: QueryRequest):
    """Hybrid retrieval over past meeting chunks (dense + BM25 + RRF)."""
    return svc().search(req.query, title=req.title or "", top_k=req.top_k,
                        date_from=req.date_from, date_to=req.date_to,
                        exclude_id=req.exclude_id)


@router.get("/search")
def search(query: str, title: str = "", top_k: Optional[int] = None,
           date_from: Optional[str] = None, date_to: Optional[str] = None,
           exclude_id: Optional[str] = None):
    """GET convenience wrapper around the same hybrid retrieval."""
    return svc().search(query, title=title, top_k=top_k,
                        date_from=date_from, date_to=date_to, exclude_id=exclude_id)
