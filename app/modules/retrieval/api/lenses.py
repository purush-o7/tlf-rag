import logging
from collections import Counter

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.responses import ApiSuccess, success_response
from app.modules.retrieval.api._deps import retrieval
from app.modules.retrieval.service import RetrievalService
from app.modules.tags.lenses import LENSES

logger = logging.getLogger(__name__)
router = APIRouter()


class LensData(BaseModel):
    name: str
    hint: str
    tags: int


@router.get("/lenses", response_model=ApiSuccess)
async def list_lenses(svc: RetrievalService = Depends(retrieval)):
    """The 15 lenses and how many canonical tags each one holds in this corpus."""
    counts = Counter(svc.index.tag_lens)
    data = [LensData(name=n, hint=h, tags=counts.get(n, 0)).model_dump() for n, h in LENSES.items()]
    return success_response(data={"lenses": data, "tags": len(svc.index.tags),
                                  "vocabulary": svc.index.vocab_source})
