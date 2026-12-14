"""Evaluation report endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Response

router = APIRouter()


@router.get("/evaluation")
def evaluation(provider: str = "mock"):
    from ...evaluation import run_evaluation
    report = run_evaluation(provider)
    return {"aggregate": report.aggregate, "samples": report.samples}


@router.get("/evaluation/report")
def evaluation_report(provider: str = "mock"):
    from ...evaluation import render_report, run_evaluation
    md = render_report(run_evaluation(provider), fmt="markdown")
    return Response(content=md, media_type="text/markdown")
