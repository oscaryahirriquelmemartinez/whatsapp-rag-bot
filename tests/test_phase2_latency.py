"""Fase 2 · presupuesto end-to-end de latencia y degradación controlada a búsqueda léxica."""

import asyncio
import time
from typing import Any

import httpx
import pytest
from psycopg_pool import AsyncConnectionPool

from src.agents.llm import LLMGateway, LLMUnavailableError
from src.config import Settings
from src.evals.fakes import ExtractiveGateway
from src.retrieval.embeddings import EmbeddingError, HashingEmbedder
from src.retrieval.ingest import ingest_document
from src.retrieval.search import search_with_status
from src.schemas.retrieval import DocumentInput, SearchRequest
from tests.test_llm import PRICES, FakeBackend

Pool = AsyncConnectionPool[Any]
TEXT = "La política de reembolso permite devolver el pedido dentro de 30 días con factura."


class SlowEmbedder:
    dims = 1536

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.calls = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        await asyncio.sleep(self.delay)
        return await HashingEmbedder().embed(texts)


class FailingEmbedder:
    dims = 1536

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise self.error


async def _seed(pool: Pool, tenant: str, **kwargs: Any) -> None:
    await ingest_document(
        pool,
        HashingEmbedder(),
        DocumentInput(tenant_id=tenant, source_id="faq", title="FAQ", text=TEXT, **kwargs),
    )


def test_latency_defaults_match_sla() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.embedding_timeout_seconds <= 1.0 and settings.embedding_max_attempts <= 2
    assert settings.embedding_budget_seconds < settings.turn_budget_standard_seconds <= 5.0
    assert settings.turn_budget_agentic_seconds <= 20.0


@pytest.mark.integration
async def test_slow_embeddings_degrade_to_lexical_search(pool: Pool, prefix: str) -> None:
    tenant = f"{prefix}_a"
    await _seed(pool, tenant)
    embedder = SlowEmbedder(delay=5.0)
    started = time.perf_counter()
    outcome = await search_with_status(
        pool,
        embedder,  # type: ignore[arg-type]
        SearchRequest(tenant_id=tenant, query="reembolso del pedido con factura"),
        embed_budget_seconds=0.2,
    )
    assert time.perf_counter() - started < 1.5  # no esperó los 5 s
    assert outcome.degraded is True
    [hit] = outcome.chunks
    assert hit.source_id == "faq" and hit.vector_rank is None and hit.lexical_rank == 1


@pytest.mark.integration
@pytest.mark.parametrize(
    "error", [httpx.ConnectError("x"), httpx.ReadTimeout("x"), EmbeddingError("tamaño")]
)
async def test_embedding_failures_degrade_instead_of_aborting(
    pool: Pool, prefix: str, error: Exception
) -> None:
    tenant = f"{prefix}_a"
    await _seed(pool, tenant)
    outcome = await search_with_status(
        pool,
        FailingEmbedder(error),  # type: ignore[arg-type]
        SearchRequest(tenant_id=tenant, query="reembolso pedido"),
        embed_budget_seconds=1.0,
    )
    assert outcome.degraded and [c.source_id for c in outcome.chunks] == ["faq"]


@pytest.mark.integration
async def test_healthy_embeddings_are_not_degraded(pool: Pool, prefix: str) -> None:
    tenant = f"{prefix}_a"
    await _seed(pool, tenant)
    outcome = await search_with_status(
        pool,
        HashingEmbedder(),
        SearchRequest(tenant_id=tenant, query="reembolso del pedido con factura"),
        embed_budget_seconds=1.0,
    )
    assert not outcome.degraded
    assert outcome.chunks[0].vector_rank == 1 and outcome.chunks[0].lexical_rank == 1


@pytest.mark.integration
async def test_degraded_mode_keeps_tenant_and_acl_filters(pool: Pool, prefix: str) -> None:
    a, b = f"{prefix}_a", f"{prefix}_b"
    await _seed(pool, a)
    await _seed(pool, b)  # mismo texto en OTRO tenant
    await ingest_document(
        pool,
        HashingEmbedder(),
        DocumentInput(
            tenant_id=a,
            source_id="privado",
            title="privado",
            text="reembolso interno del pedido solo para personal",
            acl_groups=["staff"],
        ),
    )

    async def run(tenant: str, groups: list[str]) -> set[str]:
        outcome = await search_with_status(
            pool,
            SlowEmbedder(5.0),  # type: ignore[arg-type]
            SearchRequest(tenant_id=tenant, query="reembolso pedido", acl_groups=groups),
            embed_budget_seconds=0.1,
        )
        assert outcome.degraded
        return {c.source_id for c in outcome.chunks}

    assert await run(a, []) == {"faq"}  # sin grupo: no ve el privado
    assert await run(a, ["staff"]) == {"faq", "privado"}
    assert await run(a, ["otro"]) == {"faq"}
    assert await run(f"{prefix}_nadie", ["staff"]) == set()  # tenant ajeno: nada
    async with pool.connection() as conn:  # los chunks devueltos pertenecen al tenant pedido
        cur = await conn.execute(
            "SELECT DISTINCT tenant_id FROM chunks WHERE tenant_id LIKE %s", (f"{prefix}%",)
        )
        assert {r[0] for r in await cur.fetchall()} == {a, b}


@pytest.mark.integration
async def test_rag_turn_survives_embedding_timeout_within_budget(make_env: Any) -> None:
    env = await make_env(embedder=SlowEmbedder(delay=10.0), gateway=ExtractiveGateway())
    started = time.perf_counter()
    result = await env.orchestrator.answer(
        env.tenant, "¿Puedo devolver el pedido con factura?", [], user_id="u1"
    )
    assert time.perf_counter() - started < 3.0  # muy por debajo del SLA de 5 s
    assert result.retrieval_degraded is True and result.route == "rag"
    assert result.decision.action == "answer"  # el turno NO se abortó


async def test_gateway_respects_remaining_turn_budget() -> None:
    class Slow:
        async def complete(self, **_: Any) -> Any:
            await asyncio.sleep(5)

    gateway = LLMGateway(
        Slow(),  # type: ignore[arg-type]
        model="main",
        fallback_model="fb",
        prices_per_mtok=PRICES,
        max_tokens=64,
        timeout_seconds=30,
        total_timeout_seconds=20,
    )
    started = time.perf_counter()
    with pytest.raises(LLMUnavailableError):
        await gateway.complete("s", "u", budget_seconds=0.2)  # lo que queda del turno
    assert time.perf_counter() - started < 1.5
    with pytest.raises(LLMUnavailableError, match="presupuesto"):
        await gateway.complete("s", "u", budget_seconds=0)  # presupuesto ya agotado


@pytest.mark.integration
async def test_exhausted_turn_budget_hands_off_instead_of_hanging(make_env: Any) -> None:
    from src.agents.llm import RawCompletion

    backend = FakeBackend({"main": [RawCompletion("{}", 1, 1)], "fb": []})
    gateway = LLMGateway(
        backend,
        model="main",
        fallback_model="fb",
        prices_per_mtok=PRICES,
        max_tokens=64,
        timeout_seconds=5,
    )
    env = await make_env(gateway=gateway)
    result = await env.orchestrator._rag.answer(  # noqa: SLF001
        env.tenant, "¿Puedo devolver el pedido con factura?", [], user_id="u1", budget_seconds=0.0
    )
    assert result.decision.action == "handoff"
    # Con el turno agotado se corta ya en la recuperación (antes de gastar un solo token).
    assert result.decision.handoff_reason in {"retrieval_timeout", "llm_unavailable"}
    assert backend.calls == []  # sin presupuesto, ni siquiera se llamó al modelo
