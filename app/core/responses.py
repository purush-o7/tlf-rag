"""The response envelope every endpoint returns: ApiSuccess, ApiError or ApiFailure."""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse
from pydantic import BaseModel


class ApiSuccess(BaseModel):
    success: bool = True
    message: str = ""
    data: Any = None


class ApiError(BaseModel):
    success: bool = False
    message: str
    code: str


class ApiFailure(BaseModel):
    success: bool = False
    message: str


def success_response(data: Any = None, message: str = "") -> dict:
    return ApiSuccess(data=data, message=message).model_dump()


def error_response(message: str, code: str, status_code: int = 400) -> JSONResponse:
    """A request the caller can fix (bad input, not found, rate limited)."""
    return JSONResponse(status_code=status_code,
                        content=ApiError(message=message, code=code).model_dump())


def failure_response(message: str, status_code: int = 500) -> JSONResponse:
    """Something on our side or upstream failed."""
    return JSONResponse(status_code=status_code, content=ApiFailure(message=message).model_dump())
