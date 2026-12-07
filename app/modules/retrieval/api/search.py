import logging
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from app.core.rate_limit import rate_limit
from app.core.responses import ApiSuccess, success_response
from app.core.settings import get_settings
from app.modules.retrieval.api._deps import retrieval
from app.modules.retrieval.present import result_dict
from app.modules.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)
router = APIRouter()


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3)
    mode: Literal["map", "tlf", "hybrid", "dense", "bm25"] = "map"
    k: int = Field(10, ge=1, le=30)
    rerank: bool = True

    @field_validator("query")
    @classmethod
    def _length(cls, v: str) -> str:
        v = v.strip()
        limit = get_settings().max_query_chars
        if len(v) > limit:
            raise ValueError(f"must be at most {limit} characters")
        return v


@router.post("/search", response_model=ApiSuccess,
             dependencies=[Depends(rate_limit("search"))])
async def search(request: SearchRequest, svc: RetrievalService = Depends(retrieval)):
    """Retrieve concept units for a query. `map` has Claude write search questions from the tag map first."""
    result = await svc.search(request.query, mode=request.mode, k=request.k, rerank=request.rerank)
    return success_response(data=result_dict(svc.index, result),
                            message=f"{len(result.hits)} units")
