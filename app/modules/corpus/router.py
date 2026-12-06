from fastapi import APIRouter

from app.modules.corpus.api.books import router as books_router
from app.modules.corpus.api.unit import router as unit_router

router = APIRouter(tags=["Corpus"])
router.include_router(books_router)
router.include_router(unit_router)
