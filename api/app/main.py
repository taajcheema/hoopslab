"""HoopsLab API - FastAPI application factory.

Creates and configures the FastAPI application with CORS, Request-ID logging,
optional private access token enforcement, structured error handling, lifespan
cache warming, all /api routers, and optional SERVE_UI=true static SPA serving.
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError as PydanticValidationError

from api.app.config import DEFAULT_CORS_ORIGIN_REGEX, get_settings
from api.app.exceptions import APIError
from api.app.middleware import (
    PrivateAccessTokenMiddleware,
    RequestIDLogFilter,
    RequestIDMiddleware,
    get_request_id,
)
from api.app.routers import (
    arena,
    bets,
    forward,
    live,
    playoffs,
    predictions,
    rankings,
    series,
    teams,
)
from api.app.schemas import ErrorDetail, ErrorResponse, HealthResponse
from api.shared.series_service import get_series_service
from api.shared.storage import get_storage

API_PREFIX = "/api"


def _configure_logging() -> None:
    """Configure root logging with Request-ID filter."""
    handler = logging.StreamHandler()
    handler.addFilter(RequestIDLogFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(request_id)s] %(levelname)s: %(message)s")
    )
    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(logging.INFO)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Startup/shutdown lifespan handler — warms local data, model, and playoff sim caches."""
    try:
        get_storage().warm_cache()
        get_series_service().simulate_playoffs(
            n_sims=get_settings().default_sim_count,
            seed=42,
        )
    except Exception as exc:
        logging.error("Lifespan cache warm failed (will lazy-load on demand): %s", exc)
    yield


def _register_exception_handlers(app: FastAPI) -> None:
    """Register structured JSON exception handlers with X-Request-ID propagation."""

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        request_id = get_request_id()
        logging.warning("API error: %s - %s", exc.code, exc.message)
        body = ErrorResponse(detail=exc.message, error=ErrorDetail(code=exc.code, message=exc.message))
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id} if request_id else {},
        )

    @app.exception_handler(PydanticValidationError)
    async def pydantic_validation_handler(
        request: Request, exc: PydanticValidationError
    ) -> JSONResponse:
        request_id = get_request_id()
        errors = exc.errors()
        message = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in errors)
        body = ErrorResponse(detail=message, error=ErrorDetail(code="validation_error", message=message))
        return JSONResponse(
            status_code=400,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id} if request_id else {},
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = get_request_id()
        logging.exception("Unexpected error: %s", exc)
        body = ErrorResponse(
            detail="Internal server error",
            error=ErrorDetail(code="internal_error", message="Internal server error"),
        )
        return JSONResponse(
            status_code=500,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id} if request_id else {},
        )


def create_app() -> FastAPI:
    """Create and configure the HoopsLab FastAPI application."""
    _configure_logging()
    settings = get_settings()

    app = FastAPI(
        title="HoopsLab API",
        description=(
            "HoopsLab - Quantitative NBA Regular Season & Playoffs Prediction, "
            "Best-of-7 Series & Play-In Monte Carlo Simulation, and Live 48m Win Probability API"
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=_lifespan,
    )

    # Middleware stack (last added runs outermost)
    app.add_middleware(PrivateAccessTokenMiddleware)
    app.add_middleware(RequestIDMiddleware)

    cors_origins = settings.effective_cors_origins
    allow_all = "*" in cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else cors_origins,
        allow_origin_regex=None if allow_all else DEFAULT_CORS_ORIGIN_REGEX,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_exception_handlers(app)

    api_router = APIRouter(prefix=API_PREFIX)
    api_router.include_router(rankings.router, tags=["Rankings"])
    api_router.include_router(teams.router, tags=["Teams"])
    api_router.include_router(predictions.router, tags=["Predictions"])
    api_router.include_router(series.router, tags=["Series"])
    api_router.include_router(playoffs.router, tags=["Playoffs"])
    api_router.include_router(live.router, tags=["Live"])
    api_router.include_router(forward.router, tags=["Forward"])
    api_router.include_router(arena.router, tags=["Arena"])
    api_router.include_router(bets.router, tags=["Bets"])

    @api_router.get("/health", tags=["Health"], response_model=HealthResponse)
    async def health_check() -> HealthResponse:
        """Health check reporting loaded pure-JSON models."""
        storage = get_storage()
        return HealthResponse(
            status="healthy",
            service="hoopslab-api",
            version="1.0.0",
            season=storage.season,
            models_loaded={
                "regseason": storage.load_model_artifact("regseason") is not None,
                "playoffs": storage.load_model_artifact("playoffs") is not None,
                "live_48m": storage.load_model_artifact("live_48m") is not None,
            },
        )

    app.include_router(api_router)

    # Optional static UI serving when SERVE_UI=true and ui/dist exists
    ui_dist_dir = settings.effective_root / "ui" / "dist"
    if settings.serve_ui and ui_dist_dir.is_dir():
        assets_dir = ui_dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="ui-assets")

        index_html = ui_dist_dir / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path == "api":
                return JSONResponse(status_code=404, content={"detail": "Not found"})
            candidate = (ui_dist_dir / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and str(candidate).startswith(str(ui_dist_dir.resolve()))
            ):
                return FileResponse(str(candidate))
            if index_html.is_file():
                return FileResponse(str(index_html))
            return JSONResponse(status_code=404, content={"detail": "Not found"})

    return app
