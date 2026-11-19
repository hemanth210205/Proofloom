"""Application error types and the uniform error envelope handlers.

Every error response has the shape ``{"error": {"code", "message", "details"}}``.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from proofloom.llm.errors import LLMError, classify

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for expected, client-facing errors."""

    status_code: int = status.HTTP_400_BAD_REQUEST
    code: str = "bad_request"

    def __init__(self, message: str, *, details: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    code = "conflict"


class AuthenticationError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    code = "unauthorized"


class PermissionDeniedError(AppError):
    status_code = status.HTTP_403_FORBIDDEN
    code = "forbidden"


class ServiceUnavailableError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "service_unavailable"


def error_body(code: str, message: str, details: Any | None = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details}}


_HTTP_CODE_NAMES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "validation_error",
    429: "rate_limited",
    503: "service_unavailable",
}


async def _app_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)
    headers = {"WWW-Authenticate": "Bearer"} if isinstance(exc, AuthenticationError) else None
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(exc.code, exc.message, exc.details),
        headers=headers,
    )


async def _http_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = _HTTP_CODE_NAMES.get(exc.status_code, "http_error")
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(code, str(exc.detail)),
        headers=getattr(exc, "headers", None),
    )


async def _validation_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    # Strip raw input values from the details so submitted passwords are never echoed back.
    details = [
        {"loc": list(err.get("loc", ())), "msg": err.get("msg"), "type": err.get("type")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=error_body("validation_error", "Request validation failed", details),
    )


# HTTP status per public LLM error code (proofloom.llm.errors.classify). A stable API contract.
_LLM_HTTP_STATUS: dict[str, int] = {
    "llm_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
    "llm_model_not_installed": status.HTTP_503_SERVICE_UNAVAILABLE,
    "llm_busy": status.HTTP_503_SERVICE_UNAVAILABLE,
    "llm_resources": status.HTTP_503_SERVICE_UNAVAILABLE,
    "llm_timeout": status.HTTP_504_GATEWAY_TIMEOUT,
    "input_too_large": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "llm_bad_output": status.HTTP_502_BAD_GATEWAY,
    "llm_misconfigured": status.HTTP_502_BAD_GATEWAY,
    "llm_schema_rejected": status.HTTP_500_INTERNAL_SERVER_ERROR,
    "llm_provider_error": status.HTTP_502_BAD_GATEWAY,
    "llm_error": status.HTTP_502_BAD_GATEWAY,
}
LLM_BUSY_RETRY_AFTER_SECONDS = 5


async def _llm_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Content-free response: fixed message, stable code, internal reason. The exception text
    (which may hold provider output) and ``last_output`` never reach the client or the log."""
    assert isinstance(exc, LLMError)
    info = classify(exc)
    logger.warning("llm error", extra={
        "path": request.url.path, "code": info.code, "reason": exc.reason,
        "error_type": type(exc).__name__})
    headers = (
        {"Retry-After": str(LLM_BUSY_RETRY_AFTER_SECONDS)} if info.code == "llm_busy" else None
    )
    return JSONResponse(
        status_code=_LLM_HTTP_STATUS.get(info.code, status.HTTP_502_BAD_GATEWAY),
        content=error_body(info.code, info.message,
                           {"reason": exc.reason, "retryable": info.retryable}),
        headers=headers,
    )


async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error", extra={"path": request.url.path})
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_body("internal_error", "An unexpected error occurred"),
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _app_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(LLMError, _llm_error_handler)  # before the catch-all
    app.add_exception_handler(Exception, _unhandled_error_handler)
