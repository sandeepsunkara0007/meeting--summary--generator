from fastapi import APIRouter

from .evaluation import router as evaluation_router
from .meetings import router as meetings_router
from .query import router as query_router

router = APIRouter()
router.include_router(meetings_router)
router.include_router(query_router)
router.include_router(evaluation_router)

__all__ = ["router"]
