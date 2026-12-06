"""Endpoint-private helpers: read the answer service from app state."""

from __future__ import annotations

from fastapi import Request

from app.core.exceptions import NotReadyError
from app.modules.answer.service import AnswerService


def answers(request: Request) -> AnswerService:
    svc = getattr(request.app.state, "answers", None)
    if svc is None:
        raise NotReadyError("The corpus index is not loaded yet")
    return svc
