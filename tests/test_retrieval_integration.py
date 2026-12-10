from typing import Any

import pytest
from psycopg_pool import AsyncConnectionPool

from src.evals.recall import run_recall_eval
from src.retrieval.embeddings import HashingEmbedder
from src.retrieval.ingest import ingest_document
from src.retrieval.search import hybrid_search
from src.schemas.retrieval import DocumentInput, SearchRequest

pytestmark = pytest.mark.integration

Pool = AsyncConnectionPool[Any]
TEXT = "La política de reembolso permite devolver el pedido dentro de 30 días con factura."


def doc(tenant: str, source: str = "faq-1", text: str = TEXT, **kwargs: Any) -> DocumentInput:
    return DocumentInput(tenant_id=tenant, source_id=source, title="FAQ", text=text, **kwargs)


async def search(pool: Pool, tenant: str, query: str, **kwargs: Any) -> list[Any]:
    return await hybrid_search(
        pool, HashingEmbedder(), SearchRequest(tenant_id=tenant, query=query, **kwargs)
    )


async def test_ingest_is_idempotent(pool: Pool, prefix: str) -> None:
    tenant, embedder = f"{prefix}_a", HashingEmbedder()
    first = await ingest_document(pool, embedder, doc(tenant))
    again = await ingest_document(pool, embedder, doc(tenant))
    changed = await ingest_document(pool, embedder, doc(tenant, text=TEXT + " Nuevo párrafo."))
    assert (first.status, again.status, changed.status) == ("created", "unchanged", "updated")
    assert first.document_id == again.document_id == changed.document_id
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT count(*) FROM chunks WHERE tenant_id = %s", (tenant,))
        row = await cur.fetchone()
        docs_cur = await conn.execute(
            "SELECT count(*) FROM documents WHERE tenant_id = %s", (tenant,)
        )
        docs = await docs_cur.fetchone()
    assert row is not None and docs is not None
    assert row[0] == changed.chunks == 1 and docs[0] == 1


async def test_tenant_isolation_in_search(pool: Pool, prefix: str) -> None:
    a, b, embedder = f"{prefix}_a", f"{prefix}_b", HashingEmbedder()
    await ingest_document(pool, embedder, doc(a, "a-doc", text=TEXT + " Secreto exclusivo alfa."))
    await ingest_document(pool, embedder, doc(b, "b-doc", text=TEXT + " Secreto exclusivo beta."))

    results_a = await search(pool, a, "reembolso del pedido")
    results_b = await search(pool, b, "reembolso del pedido")
    assert [r.source_id for r in results_a] == ["a-doc"]
    assert [r.source_id for r in results_b] == ["b-doc"]
    assert "beta" not in results_a[0].content and "alfa" not in results_b[0].content

    # El texto exclusivo de B no aparece al buscar como A (ni por vector ni por léxico).
    assert await search(pool, a, "Secreto exclusivo beta") != []  # A solo ve lo suyo
    assert all(r.source_id == "a-doc" for r in await search(pool, a, "Secreto exclusivo beta"))
    assert await search(pool, f"{prefix}_nobody", "reembolso") == []

    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT tenant_id FROM chunks WHERE id::text = ANY(%s)",
            ([r.chunk_id for r in results_a],),
        )
        assert {row[0] for row in await cur.fetchall()} == {a}


async def test_acl_groups_filter_results(pool: Pool, prefix: str) -> None:
    tenant, embedder = f"{prefix}_a", HashingEmbedder()
    await ingest_document(pool, embedder, doc(tenant, "public", text="Horario público de soporte."))
    await ingest_document(
        pool,
        embedder,
        doc(tenant, "private", text="Horario interno de soporte.", acl_groups=["staff"]),
    )
    anonymous = {r.source_id for r in await search(pool, tenant, "horario de soporte")}
    staff = {
        r.source_id for r in await search(pool, tenant, "horario de soporte", acl_groups=["staff"])
    }
    other = {
        r.source_id for r in await search(pool, tenant, "horario de soporte", acl_groups=["x"])
    }
    assert anonymous == other == {"public"}
    assert staff == {"public", "private"}


async def test_hybrid_returns_both_rank_signals_and_flags(pool: Pool, prefix: str) -> None:
    tenant, embedder = f"{prefix}_a", HashingEmbedder()
    await ingest_document(
        pool, embedder, doc(tenant, "m", is_monetization_sensitive=True, is_legal_sensitive=True)
    )
    [hit] = await search(pool, tenant, "reembolso del pedido con factura")
    assert hit.vector_rank == 1 and hit.lexical_rank == 1
    assert hit.is_monetization_sensitive and hit.is_legal_sensitive
    assert hit.score == pytest.approx((1.0 + 0.75) / 61)  # RRF ponderado: vector 1.0, léxico 0.75


async def test_search_survives_hostile_query(pool: Pool, prefix: str) -> None:
    tenant = f"{prefix}_a"
    await ingest_document(pool, HashingEmbedder(), doc(tenant))
    await search(pool, tenant, "'; DROP TABLE chunks; -- & | ! ( ) :*")
    assert await search(pool, tenant, "reembolso")


async def test_recall_at_5_meets_target(pool: Pool, prefix: str) -> None:
    tenant = f"{prefix}_eval"
    # Un segundo tenant con el mismo corpus no debe alterar el resultado del primero.
    await run_recall_eval(pool, HashingEmbedder(), f"{prefix}_other")
    report = await run_recall_eval(pool, HashingEmbedder(), tenant, k=5)
    assert report.cases >= 50
    assert report.recall_at_k >= 0.90, report.misses
    assert report.passed
