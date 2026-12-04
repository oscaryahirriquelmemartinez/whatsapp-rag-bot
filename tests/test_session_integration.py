import asyncio

import pytest
from redis.asyncio import Redis

from src.memory.session import SessionStore
from src.schemas.memory import HistoryMessage

pytestmark = pytest.mark.integration


def store(redis: Redis, prefix: str, **kwargs: int) -> SessionStore:
    return SessionStore(redis, prefix=prefix, **kwargs)


async def test_claim_message_is_idempotent_with_ttl(redis: Redis, prefix: str) -> None:
    s = store(redis, prefix, idempotency_ttl=60, in_progress_ttl=30)
    assert await s.claim_message("t1", "wamid.1") is True
    assert await s.claim_message("t1", "wamid.1") is False
    assert await s.claim_message("t2", "wamid.1") is True  # otro tenant, otra clave
    keys = [k async for k in redis.scan_iter(match=f"{prefix}:msg:t1:*")]
    assert len(keys) == 1 and "wamid" not in keys[0]  # el id no se guarda en claro
    assert 0 < await redis.ttl(keys[0]) <= 30  # `in_progress`: TTL corto
    await s.complete_message("t1", "wamid.1")
    assert 30 < await redis.ttl(keys[0]) <= 60  # `done`: TTL completo
    await s.release_message("t1", "wamid.1")
    assert await s.claim_message("t1", "wamid.1") is True


async def test_concurrent_claims_only_one_wins(redis: Redis, prefix: str) -> None:
    s = store(redis, prefix)
    results = await asyncio.gather(*[s.claim_message("t1", "same") for _ in range(10)])
    assert results.count(True) == 1


async def test_history_is_capped_ttl_and_tenant_scoped(redis: Redis, prefix: str) -> None:
    s = store(redis, prefix, history_max_messages=4, history_ttl=120)
    for i in range(5):
        await s.append_history(
            "t1",
            "+5215500000000",
            [
                HistoryMessage(role="user", content=f"u{i}"),
                HistoryMessage(role="assistant", content=f"a{i}"),
            ],
        )
    history = await s.get_history("t1", "+5215500000000")
    assert [m.content for m in history] == ["u3", "a3", "u4", "a4"]
    assert await s.get_history("t2", "+5215500000000") == []
    keys = [k async for k in redis.scan_iter(match=f"{prefix}:hist:t1:*")]
    assert len(keys) == 1 and "5215500000000" not in keys[0]
    assert 0 < await redis.ttl(keys[0]) <= 120


async def test_rate_limit_per_user_and_per_tenant(redis: Redis, prefix: str) -> None:
    s = store(redis, prefix)
    outcomes = [
        await s.check_rate_limit("t1", "u1", user_limit=3, tenant_limit=100) for _ in range(5)
    ]
    assert [o.allowed for o in outcomes] == [True, True, True, False, False]
    assert outcomes[3].scope == "user" and outcomes[3].retry_after_seconds > 0
    # Otro usuario del mismo tenant no está bloqueado.
    assert (await s.check_rate_limit("t1", "u2", user_limit=3, tenant_limit=100)).allowed

    tenant_outcomes = [
        await s.check_rate_limit("t3", f"user{i}", user_limit=10, tenant_limit=2) for i in range(4)
    ]
    assert [o.allowed for o in tenant_outcomes] == [True, True, False, False]
    assert tenant_outcomes[2].scope == "tenant"


async def test_rate_limit_window_expires(redis: Redis, prefix: str) -> None:
    s = SessionStore(redis, prefix=prefix, rate_window_seconds=1)
    assert (await s.check_rate_limit("t1", "u1", user_limit=1, tenant_limit=10)).allowed
    assert not (await s.check_rate_limit("t1", "u1", user_limit=1, tenant_limit=10)).allowed
    await asyncio.sleep(1.2)
    assert (await s.check_rate_limit("t1", "u1", user_limit=1, tenant_limit=10)).allowed
