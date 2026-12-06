import logging

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.exceptions import NotFoundError
from app.core.responses import ApiSuccess, success_response
from app.modules.corpus.api._deps import corpus

logger = logging.getLogger(__name__)
router = APIRouter()


class UnitData(BaseModel):
    id: str
    book: str
    book_title: str
    chapter: str
    title: str
    concept: str
    category: str
    synopsis: str
    content: str
    psychology: str
    tags: list[str]
    tags_raw: list[str]


@router.get("/units/{unit_id:path}", response_model=ApiSuccess)
async def get_unit(unit_id: str, state=Depends(corpus)):
    """One concept unit in full."""
    books, units = state
    u = units.get(unit_id)
    if u is None:
        raise NotFoundError(f"No unit {unit_id!r}")
    b = books.get(u.book)
    data = UnitData(id=u.id, book=u.book, book_title=b.title if b else u.book, chapter=u.chapter,
                    title=u.title, concept=u.concept, category=u.category, synopsis=u.synopsis,
                    content=u.content.strip(), psychology=u.psychology, tags=u.tags,
                    tags_raw=u.tags_raw)
    return success_response(data=data.model_dump())
