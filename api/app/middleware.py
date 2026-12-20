"""Request processing middleware for HoopsLab API."""

from __future__ import annotations

import logging
import time
import uuid
from contextvars import ContextVar
from typing import Optional

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from api.app.config import get_settings

request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def get_request_id() -> Optional[str]:
    """Return the active request ID from contextvars."""
    return request_id_var.get()


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Assigns a request ID, logs request latency, and echoes X-Request-ID."""

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_var.set(request_id)
        request.state.request_id = request_id

        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)

        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = request_id
        logging.info(
            "%s %s status=%d duration=%.1fms request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response


class RequestIDLogFilter(logging.Filter):
    """Injects request_id into every Python log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


class PrivateAccessTokenMiddleware(BaseHTTPMiddleware):
    """Enforce optional PRIVATE_ACCESS_TOKEN on /api/* (excluding /api/health)."""

    async def dispatch(self, request: Request, call_next) -> Response:
        token = get_settings().private_access_token
        path = request.url.path
        if token and path.startswith("/api") and path != "/api/health":
            provided = request.headers.get("X-Access-Token") or request.query_params.get("token")
            if provided != token:
                return JSONResponse(
                    status_code=401,
                    content={
                        "type": "error",
                        "error": {
                            "code": "authentication_required",
                            "message": "Valid X-Access-Token header or token query parameter required",
                        },
                    },
                )
        return await call_next(request)
