"""Búsqueda híbrida: pgvector (coseno) + full-text (tsvector) fusionadas con RRF.

Toda consulta SQL filtra por `tenant_id` y ACL. No existe ruta de búsqueda sin tenant.
"""

import asyncio
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from src.observability.logging import get_logger
from src.observability.tracing import stage
from src.retrieval.embeddings import Embedder
from src.retrieval.ingest import vector_literal
from src.retrieval.rerank import Reranker
from src.schemas.retrieval import RetrievedChunk, SearchRequest

logger = get_logger("whatsapp_rag_bot.search")

_ACL = "(cardinality(c.acl_groups) = 0 OR c.acl_groups && %(groups)s::text[])"
_COLUMNS = """
    c.id::text AS chunk_id, d.source_id, d.title, c.chunk_index, c.content, c.language,
    c.is_monetization_sensitive, c.is_legal_sensitive
"""
_VECTOR_SQL = f"""
    SELECT {_COLUMNS}
    FROM chunks c JOIN documents d ON d.id = c.document_id AND d.tenant_id = c.tenant_id
    WHERE c.tenant_id = %(tenant)s AND {_ACL} AND c.embedding IS NOT NULL
    ORDER BY c.embedding <=> %(embedding)s::vector, c.id
    LIMIT %(limit)s
"""
# Rank léxico = suma es+en (no GREATEST): con GREATEST la config inglesa, que no descarta "en"
# ni "sobre", empataba a todos los chunks y aplanaba el match exacto en español.
_LEXICAL_SQL = f"""
    WITH q AS (
        SELECT to_tsquery('spanish', %(query)s) AS es, to_tsquery('english', %(query)s) AS en
    )
    SELECT {_COLUMNS}
    FROM chunks c JOIN documents d ON d.id = c.document_id AND d.tenant_id = c.tenant_id, q
    WHERE c.tenant_id = %(tenant)s AND {_ACL} AND (c.tsv_es @@ q.es OR c.tsv_en @@ q.en)
    ORDER BY ts_rank_cd(c.tsv_es, q.es) + ts_rank_cd(c.tsv_en, q.en) DESC, c.id
    LIMIT %(limit)s
"""


def lexical_query(text: str) -> str | None:
    """Convierte texto libre en una consulta `to_tsquery` segura (palabras unidas con OR)."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    words = list(dict.fromkeys(re.findall(r"[^\W_]{2,}", normalized)))[:32]
    return " | ".join(words) if words else None


DEFAULT_RRF_VECTOR_WEIGHT = 1.0
DEFAULT_RRF_LEXICAL_WEIGHT = 0.75


def rrf_fuse(
    rankings: list[list[str]], *, k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[str, float]]:
    """RRF ponderado: score = Σ w_i/(k + rank_i). Desempates deterministas por id.

    `weights=None` equivale a peso 1.0 por ranking (RRF clásico).
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    elif len(weights) != len(rankings):
        raise ValueError("weights debe tener la misma longitud que rankings")
    if any(not w > 0 for w in weights):
        raise ValueError("cada peso de RRF debe ser > 0")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class RetrievalTimeoutError(RuntimeError):
    """La consulta a la base excedió el presupuesto de tiempo del turno."""


@dataclass(frozen=True)
class SearchOutcome:
    chunks: list[RetrievedChunk]
    degraded: bool  # True: los embeddings agotaron su presupuesto -> solo búsqueda léxica


async def search_with_status(
    pool: AsyncConnectionPool[Any],
    embedder: Embedder,
    request: SearchRequest,
    *,
    candidates: int = 20,
    rrf_k: int = 60,
    rrf_vector_weight: float = DEFAULT_RRF_VECTOR_WEIGHT,
    rrf_lexical_weight: float = DEFAULT_RRF_LEXICAL_WEIGHT,
    embed_budget_seconds: float | None = None,
    search_budget_seconds: float | None = None,
    reranker: Reranker | None = None,
) -> SearchOutcome:
    """Búsqueda híbrida con degradación controlada a BM25/full-text.

    El filtro SQL por `tenant_id` y `acl_groups` es idéntico en ambos modos.
    `search_budget_seconds` acota TODO (embeddings + SQL + rerank): el embedding se degrada a
    léxico, el rerank conserva el orden RRF y solo la SQL lanza `RetrievalTimeoutError`.
    """
    if not request.tenant_id.strip():  # defensa en profundidad ante `model_construct`
        raise ValueError("tenant_id es obligatorio para buscar")
    loop = asyncio.get_running_loop()
    deadline = None if search_budget_seconds is None else loop.time() + search_budget_seconds

    def left() -> float | None:
        return None if deadline is None else max(deadline - loop.time(), 0.0)

    def capped(budget: float | None) -> float | None:
        remaining = left()
        if budget is None:
            return remaining
        return budget if remaining is None else min(budget, remaining)

    embedding: list[float] | None = None
    with stage("embeddings") as emb_span:
        try:
            async with asyncio.timeout(capped(embed_budget_seconds)):
                [embedding] = await embedder.embed([request.query])
        except Exception as exc:  # cualquier fallo del proveedor degrada; CancelledError no
            # Respuestas 200 con HTML, JSON inválido o esquema roto también degradan a léxico.
            logger.warning("embeddings_degraded", extra={"error_type": type(exc).__name__})
            emb_span.set("degraded", True)
            emb_span.set("error_type", type(exc).__name__)
    degraded = embedding is None

    base: dict[str, Any] = {
        "tenant": request.tenant_id,
        "groups": request.acl_groups,
        "limit": candidates,
    }
    vector_rows: list[dict[str, Any]] = []
    lexical_rows: list[dict[str, Any]] = []
    with stage("retrieval", degraded=degraded) as ret_span:
        try:
            async with asyncio.timeout(left()):
                async with pool.connection() as conn, conn.transaction():
                    async with conn.cursor(row_factory=dict_row) as cur:
                        if embedding is not None:
                            await conn.execute(
                                "SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"
                            )
                            await cur.execute(
                                _VECTOR_SQL, {**base, "embedding": vector_literal(embedding)}
                            )
                            vector_rows = await cur.fetchall()
                        query = lexical_query(request.query)
                        if query is not None:
                            await cur.execute(_LEXICAL_SQL, {**base, "query": query})
                            lexical_rows = await cur.fetchall()
        except TimeoutError:
            ret_span.set("timeout", True)
            raise RetrievalTimeoutError("la búsqueda excedió el presupuesto de tiempo") from None
        ret_span.set("vector_hits", len(vector_rows))
        ret_span.set("lexical_hits", len(lexical_rows))

    rows = {row["chunk_id"]: row for row in [*lexical_rows, *vector_rows]}
    vector_rank = {row["chunk_id"]: i for i, row in enumerate(vector_rows, start=1)}
    lexical_rank = {row["chunk_id"]: i for i, row in enumerate(lexical_rows, start=1)}
    # Degradado (sin vector): solo existe la rama léxica y se fusiona sola.
    rankings = [[r["chunk_id"] for r in lexical_rows]]
    weights = [rrf_lexical_weight]
    if not degraded:
        rankings.insert(0, [r["chunk_id"] for r in vector_rows])
        weights.insert(0, rrf_vector_weight)
    fused = rrf_fuse(rankings, k=rrf_k, weights=weights)
    keep = candidates if reranker is not None else request.top_k
    chunks = [
        RetrievedChunk(
            **rows[chunk_id],
            score=score,
            vector_rank=vector_rank.get(chunk_id),
            lexical_rank=lexical_rank.get(chunk_id),
        )
        for chunk_id, score in fused[:keep]
    ]
    if reranker is not None and chunks:
        with stage("rerank", candidates=len(chunks)) as rerank_span:
            try:
                async with asyncio.timeout(left()):
                    chunks = await reranker.rerank(request.query, chunks, request.top_k)
            except TimeoutError:
                logger.warning("rerank_timeout")
                rerank_span.set("timeout", True)  # se conserva el orden RRF
    return SearchOutcome(chunks=chunks[: request.top_k], degraded=degraded)


async def hybrid_search(
    pool: AsyncConnectionPool[Any],
    embedder: Embedder,
    request: SearchRequest,
    *,
    candidates: int = 20,
    rrf_k: int = 60,
    rrf_vector_weight: float = DEFAULT_RRF_VECTOR_WEIGHT,
    rrf_lexical_weight: float = DEFAULT_RRF_LEXICAL_WEIGHT,
    embed_budget_seconds: float | None = None,
    search_budget_seconds: float | None = None,
    reranker: Reranker | None = None,
) -> list[RetrievedChunk]:
    outcome = await search_with_status(
        pool,
        embedder,
        request,
        candidates=candidates,
        rrf_k=rrf_k,
        rrf_vector_weight=rrf_vector_weight,
        rrf_lexical_weight=rrf_lexical_weight,
        embed_budget_seconds=embed_budget_seconds,
        search_budget_seconds=search_budget_seconds,
        reranker=reranker,
    )
    return outcome.chunks
