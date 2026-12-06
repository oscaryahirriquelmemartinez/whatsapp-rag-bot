"""Tests de Fase 4: separación liveness (/healthz) y readiness (/readyz)."""

from collections.abc import Awaitable, Callable
from typing import cast

import httpx

from src.agents.conversation import MessageProcessor
from src.api.webhook import Container
from src.config import Settings
from src.main import create_app


def _container(
    readiness_check: Callable[[], Awaitable[dict[str, bool]]] | None = None,
) -> Container:
    return Container(
        settings=Settings(),
        processor=cast(MessageProcessor, object()),
        readiness_check=readiness_check,
    )


async def test_healthz_is_ok_even_when_unconfigured() -> None:
    app = create_app(container=None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_readyz_returns_503_when_unconfigured() -> None:
    app = create_app(container=None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "reason": "unconfigured"}


async def test_readyz_returns_200_when_dependencies_are_healthy() -> None:
    async def _ok() -> dict[str, bool]:
        return {"postgres": True, "redis": True}

    app = create_app(container=_container(_ok))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "checks": {"postgres": True, "redis": True}}


async def test_readyz_returns_503_when_any_dependency_is_down() -> None:
    async def _degraded() -> dict[str, bool]:
        return {"postgres": True, "redis": False}

    app = create_app(container=_container(_degraded))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "checks": {"postgres": True, "redis": False}}


async def test_readyz_does_not_leak_exception_details() -> None:
    async def _boom() -> dict[str, bool]:
        raise RuntimeError("postgresql://secret:pass@internal-host/db")

    app = create_app(container=_container(_boom))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "reason": "check_failed"}
    assert "secret" not in resp.text
