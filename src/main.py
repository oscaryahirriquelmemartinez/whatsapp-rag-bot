"""Aplicación FastAPI."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.config import get_settings
from src.observability.logging import GENERIC_CLIENT_ERROR, configure_logging, get_logger

logger = get_logger("whatsapp_rag_bot")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    app.state.settings = settings
    logger.info("startup", extra={"app_env": settings.app_env})
    try:
        yield
    finally:
        logger.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(title="whatsapp-rag-bot", lifespan=lifespan)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_error", extra={"error_type": type(exc).__name__})
        return JSONResponse(status_code=500, content={"detail": GENERIC_CLIENT_ERROR})

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
