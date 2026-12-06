from fastapi import APIRouter

from app.modules.retrieval.api.lenses import router as lenses_router
from app.modules.retrieval.api.search import router as search_router

router = APIRouter(tags=["Retrieval"])
router.include_router(lenses_router)
router.include_router(search_router)
