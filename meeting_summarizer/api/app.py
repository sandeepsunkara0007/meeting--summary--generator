"""FastAPI application factory: `uvicorn meeting_summarizer.api:app --reload`."""
from __future__ import annotations

from fastapi import FastAPI

from .routers import router

app = FastAPI(title="Smart Meeting Summary Generator")
app.include_router(router)
