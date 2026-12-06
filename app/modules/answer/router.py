from fastapi import APIRouter

from app.modules.answer.api.ask import router as ask_router

router = APIRouter(tags=["Answer"])
router.include_router(ask_router)
