"""Endpoint-private helpers: read the loaded corpus from app state."""

from __future__ import annotations

from fastapi import Request

from app.core.exceptions import NotReadyError
from app.modules.corpus.store import Book, Unit


def corpus(request: Request) -> tuple[dict[str, Book], dict[str, Unit]]:
    books = getattr(request.app.state, "books", None)
    units = getattr(request.app.state, "units_by_id", None)
    if books is None or units is None:
        raise NotReadyError("The corpus index is not loaded yet")
    return books, units
