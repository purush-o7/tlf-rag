"""Endpoint-private helpers: read the retrieval service from app state."""

from __future__ import annotations

from fastapi import Request

from app.core.exceptions import NotReadyError
from app.modules.retrieval.service import RetrievalService


def retrieval(request: Request) -> RetrievalService:
    svc = getattr(request.app.state, "retrieval", None)
    if svc is None:
        raise NotReadyError("The corpus index is not loaded yet")
    return svc
