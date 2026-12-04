"""Fixtures de integración: PostgreSQL `whatsapp_rag` y Redis locales.

Si los servicios no están disponibles los tests de integración se omiten, salvo que
`REQUIRE_INTEGRATION=1` (entonces fallan). Cada test usa tenants y claves únicos y los limpia.
"""

import os
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest
import pytest_asyncio
from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

DB_URL = os.environ.get("TEST_DATABASE_URL", "dbname=whatsapp_rag")
REDIS_URL = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")
REQUIRE = os.environ.get("REQUIRE_INTEGRATION") == "1"


def _unavailable(reason: str) -> None:
    if REQUIRE:
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture
def prefix() -> str:
    return f"it{uuid.uuid4().hex[:8]}"


@pytest_asyncio.fixture
async def pool(prefix: str) -> AsyncIterator[AsyncConnectionPool[Any]]:
    db_pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        DB_URL, min_size=1, max_size=4, open=False
    )
    try:
        await db_pool.open(wait=True, timeout=5)
    except Exception:
        _unavailable("PostgreSQL local (whatsapp_rag) no disponible")
    try:
        yield db_pool
    finally:
        async with db_pool.connection() as conn:
            await conn.execute("DELETE FROM documents WHERE tenant_id LIKE %s", (f"{prefix}%",))
        await db_pool.close()


@pytest_asyncio.fixture
async def redis(prefix: str) -> AsyncIterator[Redis]:
    client: Redis = Redis.from_url(REDIS_URL, decode_responses=True)
    try:
        await client.ping()
    except Exception:
        _unavailable("Redis local no disponible")
    try:
        yield client
    finally:
        async for key in client.scan_iter(match=f"{prefix}*"):
            await client.delete(key)
        await client.aclose()


@pytest_asyncio.fixture
async def make_env(
    pool: AsyncConnectionPool[Any], redis: Redis, prefix: str
) -> AsyncIterator[Callable[..., Awaitable[Any]]]:
    """Fábrica del entorno de la Fase 2 (acepta overrides de gateway, reranker, planner...)."""
    import httpx

    from tests.support import build_env

    clients: list[httpx.AsyncClient] = []

    def client_factory(app: Any) -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
        clients.append(client)
        return client

    async def factory(**kwargs: Any) -> Any:
        return await build_env(pool, redis, prefix, client_factory, **kwargs)

    try:
        yield factory
    finally:
        for client in clients:
            await client.aclose()


@pytest_asyncio.fixture
async def agent_env(make_env: Callable[..., Awaitable[Any]]) -> Any:
    return await make_env()
