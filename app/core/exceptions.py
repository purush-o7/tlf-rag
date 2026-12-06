"""Domain errors and the handlers that turn every error into the response envelope."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError

from app.core.responses import error_response, failure_response

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base for errors with a stable code and HTTP status."""

    code = "app_error"
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFoundError(AppError):
    code = "not_found"
    status_code = 404


class UpstreamError(AppError):
    """A provider (Claude, Voyage) failed or refused."""

    code = "upstream_error"
    status_code = 502


class NotReadyError(AppError):
    """The index is not built yet."""

    code = "not_ready"
    status_code = 503


def install(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        return error_response(exc.message, exc.code, exc.status_code)

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException):
        return error_response(str(exc.detail), f"http_{exc.status_code}", exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return error_response(f"{where}: {first.get('msg', 'invalid request')}".strip(": "),
                              "validation_error", 422)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        logger.error("unhandled error: %s", exc, exc_info=True)
        return failure_response("An internal error occurred")
