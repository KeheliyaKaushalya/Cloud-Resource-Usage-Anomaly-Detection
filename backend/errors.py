"""Central HTTP error mapping. Internal exceptions never become client details."""
import logging

from starlette.middleware.base import BaseHTTPMiddleware

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)


async def validation_error(request: Request, exc: RequestValidationError):
    # Pydantic's input and ctx may contain arbitrary data, exceptions or NaN/Inf.
    # Return only the stable field location, error type and human-readable message.
    def safe_text(value):
        # Invalid Unicode in an extra field name must not crash JSON encoding.
        return value.encode("utf-8", errors="backslashreplace").decode("utf-8")

    issues = [
        {"loc": [safe_text(item) if isinstance(item, str) else item for item in error["loc"]],
         "msg": safe_text(error["msg"]), "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"code": "validation_error", "detail": issues})


async def http_error(request: Request, exc: HTTPException):
    if exc.status_code >= 500:
        detail = "Internal server error"
        code = "internal_error"
    else:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
        code = {400: "bad_request", 404: "not_found", 405: "method_not_allowed"}.get(
            exc.status_code, "http_error"
        )
    return JSONResponse(status_code=exc.status_code, headers=exc.headers,
                        content={"code": code, "detail": detail})


async def internal_error(request: Request, exc: Exception):
    logger.error("Unhandled API exception", exc_info=(type(exc), exc, exc.__traceback__))
    return JSONResponse(status_code=500, content={"code": "internal_error", "detail": "Internal server error"})


class ErrorBoundaryMiddleware(BaseHTTPMiddleware):
    """Keep pre-response application failures inside the browser CORS boundary."""

    async def dispatch(self, request, call_next):
        try:
            return await call_next(request)
        except Exception as exc:
            return await internal_error(request, exc)


def install_error_handlers(app: FastAPI):
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(HTTPException, http_error)
    app.add_exception_handler(Exception, internal_error)
    app.add_middleware(ErrorBoundaryMiddleware)
