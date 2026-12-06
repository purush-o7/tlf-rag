import logging

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.responses import ApiSuccess, success_response
from app.modules.corpus.api._deps import corpus

logger = logging.getLogger(__name__)
router = APIRouter()


class BookData(BaseModel):
    slug: str
    title: str
    author: str
    year: int | None
    source: str
    license: str
    units: int


@router.get("/books", response_model=ApiSuccess)
async def list_books(state=Depends(corpus)):
    """The books in the corpus, with their licence and number of concept units."""
    books, _ = state
    data = [BookData(**vars(b)).model_dump() for b in books.values()]
    return success_response(data={"books": data, "total_units": sum(b["units"] for b in data)},
                            message=f"{len(data)} books")
