import logging
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from app.core.rate_limit import rate_limit
from app.core.responses import ApiSuccess, success_response
from app.core.settings import get_settings
from app.modules.answer.api._deps import answers
from app.modules.answer.service import AnswerService
from app.modules.retrieval.present import result_dict

logger = logging.getLogger(__name__)
router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    mode: Literal["map", "tlf", "hybrid", "dense", "bm25"] = "map"
    k: int = Field(8, ge=1, le=15)
    rerank: bool = True

    @field_validator("question")
    @classmethod
    def _length(cls, v: str) -> str:
        v = v.strip()
        limit = get_settings().max_query_chars
        if len(v) > limit:
            raise ValueError(f"must be at most {limit} characters")
        return v


@router.post("/ask", response_model=ApiSuccess,
             dependencies=[Depends(rate_limit("ask"))])
async def ask(request: AskRequest, svc: AnswerService = Depends(answers)):
    """Answer a question from the corpus, citing the retrieved units as [n]."""
    a = await svc.answer(request.question, mode=request.mode, k=request.k, rerank=request.rerank)
    data = result_dict(svc.retrieval.index, a.result)
    data.update({"question": request.question, "answer": a.text, "cited": a.cited})
    return success_response(data=data)
