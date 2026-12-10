"""Aplicación FastAPI."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.api.container import build_container, is_configured
from src.api.webhook import Container, router
from src.config import get_settings
from src.llm.factory import apply_llm_profile
from src.observability.logging import GENERIC_CLIENT_ERROR, configure_logging, get_logger
from src.observability.tracing import configure_tracing, shutdown_tracing

logger = get_logger("whatsapp_rag_bot")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = apply_llm_profile(get_settings())  # LLM_TIER resuelto una vez al arrancar
    app.state.settings = settings
    configure_tracing(kind=settings.otel_exporter, service_name=settings.otel_service_name)
    async with AsyncExitStack() as stack:
        if app.state.container is None:
            if is_configured(settings):
                app.state.container = await build_container(settings, stack)
            else:
                logger.warning("webhook_disabled", extra={"reason": "configuración incompleta"})
        logger.info(
            "startup",
            extra={
                "app_env": settings.app_env,
                "llm_tier": settings.llm_tier,
                "llm_provider": settings.llm_provider,
            },
        )
        try:
            yield
        finally:
            container: Container | None = app.state.container
            if container is not None:  # drenar antes de cerrar pool/Redis
                await container.runner.drain(settings.shutdown_drain_seconds)
            logger.info("shutdown")
            shutdown_tracing()


def create_app(container: Container | None = None) -> FastAPI:
    app = FastAPI(title="whatsapp-rag-bot", lifespan=lifespan)
    app.state.container = container
    app.include_router(router)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_error", extra={"error_type": type(exc).__name__})
        return JSONResponse(status_code=500, content={"detail": GENERIC_CLIENT_ERROR})

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        active: Container | None = app.state.container
        if active is None:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "unconfigured"},
            )
        if active.readiness_check is None:
            return JSONResponse(status_code=200, content={"status": "ready", "checks": {}})
        try:
            checks = await active.readiness_check()
        except Exception as exc:
            logger.warning("readiness_check_failed", extra={"error_type": type(exc).__name__})
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "check_failed"},
            )
        if all(checks.values()):
            return JSONResponse(status_code=200, content={"status": "ready", "checks": checks})
        return JSONResponse(status_code=503, content={"status": "not_ready", "checks": checks})

    return app


app = create_app()
