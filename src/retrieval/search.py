"""Búsqueda híbrida: pgvector (coseno) + full-text (tsvector) fusionadas con RRF.

Toda consulta SQL filtra por `tenant_id` y ACL. No existe ruta de búsqueda sin tenant.
"""

import re
import unicodedata
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from src.retrieval.embeddings import Embedder
from src.retrieval.ingest import vector_literal
from src.schemas.retrieval import RetrievedChunk, SearchRequest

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
_LEXICAL_SQL = f"""
    WITH q AS (
        SELECT to_tsquery('spanish', %(query)s) AS es, to_tsquery('english', %(query)s) AS en
    )
    SELECT {_COLUMNS}
    FROM chunks c JOIN documents d ON d.id = c.document_id AND d.tenant_id = c.tenant_id, q
    WHERE c.tenant_id = %(tenant)s AND {_ACL} AND (c.tsv_es @@ q.es OR c.tsv_en @@ q.en)
    ORDER BY GREATEST(ts_rank_cd(c.tsv_es, q.es), ts_rank_cd(c.tsv_en, q.en)) DESC, c.id
    LIMIT %(limit)s
"""


def lexical_query(text: str) -> str | None:
    """Convierte texto libre en una consulta `to_tsquery` segura (palabras unidas con OR)."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    words = list(dict.fromkeys(re.findall(r"[^\W_]{2,}", normalized)))[:32]
    return " | ".join(words) if words else None


def rrf_fuse(rankings: list[list[str]], *, k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score = Σ 1/(k + rank). Desempates deterministas por id."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


async def hybrid_search(
    pool: AsyncConnectionPool[Any],
    embedder: Embedder,
    request: SearchRequest,
    *,
    candidates: int = 20,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    if not request.tenant_id.strip():  # defensa en profundidad ante `model_construct`
        raise ValueError("tenant_id es obligatorio para buscar")
    [embedding] = await embedder.embed([request.query])
    base: dict[str, Any] = {
        "tenant": request.tenant_id,
        "groups": request.acl_groups,
        "limit": candidates,
    }
    async with pool.connection() as conn, conn.transaction():
        await conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(_VECTOR_SQL, {**base, "embedding": vector_literal(embedding)})
            vector_rows = await cur.fetchall()
            query = lexical_query(request.query)
            lexical_rows: list[dict[str, Any]] = []
            if query is not None:
                await cur.execute(_LEXICAL_SQL, {**base, "query": query})
                lexical_rows = await cur.fetchall()

    rows = {row["chunk_id"]: row for row in [*lexical_rows, *vector_rows]}
    vector_rank = {row["chunk_id"]: i for i, row in enumerate(vector_rows, start=1)}
    lexical_rank = {row["chunk_id"]: i for i, row in enumerate(lexical_rows, start=1)}
    fused = rrf_fuse(
        [[r["chunk_id"] for r in vector_rows], [r["chunk_id"] for r in lexical_rows]], k=rrf_k
    )
    return [
        RetrievedChunk(
            **rows[chunk_id],
            score=score,
            vector_rank=vector_rank.get(chunk_id),
            lexical_rank=lexical_rank.get(chunk_id),
        )
        for chunk_id, score in fused[: request.top_k]
    ]
