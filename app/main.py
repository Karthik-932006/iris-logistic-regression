"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import router
from app.config import get_settings
from app.context import request_id_ctx
from app.exceptions import AppError
from app.logging_config import configure_logging, get_logger
from app.middleware import RequestContextMiddleware
from app.services.model_registry import ModelRegistry

logger = get_logger("app")

def _bind_request_id(request: Request) -> str:
    request_id = getattr(request.state, "request_id", None) or request.headers.get("x-request-id")
    if not request_id:
        request_id = request_id_ctx.get()
    if not request_id or request_id == "-":
        request_id = "unknown"
    request_id_ctx.set(request_id)
    return request_id


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings)
    registry = ModelRegistry(settings.model_path)
    app.state.registry = registry
    try:
        registry.load()
    except AppError as exc:
        # Stay up so /health can report liveness while /ready stays 503.
        logger.error(
            "model_load_failed",
            extra={"code": exc.code, "path": str(settings.model_path), "reason": exc.message},
        )
    logger.info(
        "service_started",
        extra={"environment": settings.env, "model_ready": registry.is_ready, "version": __version__},
    )
    yield
    logger.info("service_stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Iris Logistic Regression API",
        version=__version__,
        summary="Classify iris flowers from four measurements.",
        description=(
            "Multinomial logistic regression trained on Fisher's iris dataset. "
            "Measurements are standardized, then scored with the exported coefficients."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestContextMiddleware)
    app.include_router(router)

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        request_id = _bind_request_id(request)
        logger.warning(
            "app_error",
            extra={"code": exc.code, "status_code": exc.status_code, "path": request.url.path},
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_payload(request_id),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = _bind_request_id(request)
        logger.warning(
            "validation_error",
            extra={"path": request.url.path, "errors": len(exc.errors())},
        )
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "details": {"errors": jsonable_encoder(exc.errors())},
                    "request_id": request_id,
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        request_id = _bind_request_id(request)
        logger.exception("unhandled_exception", extra={"path": request.url.path})
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred.",
                    "request_id": request_id,
                }
            },
        )

    return app


app = create_app()
