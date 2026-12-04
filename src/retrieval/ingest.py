"""Ingesta idempotente: mismo (tenant_id, source_id) y mismo contenido -> sin cambios."""

import hashlib
import json
from typing import Any

from psycopg_pool import AsyncConnectionPool

from src.retrieval.chunking import chunk_text
from src.retrieval.embeddings import Embedder
from src.schemas.retrieval import DocumentInput, IngestResult

CHUNK_MAX_CHARS = 800
CHUNK_OVERLAP = 100


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vector) + "]"


def content_hash(doc: DocumentInput) -> str:
    payload = json.dumps(
        {
            "title": doc.title,
            "text": doc.text,
            "language": doc.language,
            "source_uri": doc.source_uri,
            "acl": sorted(doc.acl_groups),
            "mon": doc.is_monetization_sensitive,
            "legal": doc.is_legal_sensitive,
            "chunking": [CHUNK_MAX_CHARS, CHUNK_OVERLAP],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


async def ingest_document(
    pool: AsyncConnectionPool[Any], embedder: Embedder, doc: DocumentInput
) -> IngestResult:
    pieces = chunk_text(doc.text, max_chars=CHUNK_MAX_CHARS, overlap=CHUNK_OVERLAP)
    if not pieces:
        raise ValueError("el documento no produce chunks")
    digest = content_hash(doc)
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT id, content_hash FROM documents WHERE tenant_id = %s AND source_id = %s",
            (doc.tenant_id, doc.source_id),
        )
        existing = await cur.fetchone()
        if existing is not None and existing[1] == digest:
            count_cur = await conn.execute(
                "SELECT count(*) FROM chunks WHERE document_id = %s AND tenant_id = %s",
                (existing[0], doc.tenant_id),
            )
            count_row = await count_cur.fetchone()
            return IngestResult(
                document_id=str(existing[0]),
                status="unchanged",
                chunks=int(count_row[0]) if count_row else 0,
            )

    vectors = await embedder.embed(pieces)  # fuera de la transacción de BD

    async with pool.connection() as conn, conn.transaction():
        cur = await conn.execute(
            """
            INSERT INTO documents (tenant_id, source_id, title, source_uri, language, content_hash)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, source_id) DO UPDATE SET
                title = EXCLUDED.title, source_uri = EXCLUDED.source_uri,
                language = EXCLUDED.language, content_hash = EXCLUDED.content_hash
            RETURNING id, (xmax = 0) AS inserted
            """,
            (doc.tenant_id, doc.source_id, doc.title, doc.source_uri, doc.language, digest),
        )
        row = await cur.fetchone()
        if row is None:  # pragma: no cover - INSERT ... RETURNING siempre devuelve fila
            raise RuntimeError("no se pudo registrar el documento")
        document_id, inserted = row[0], bool(row[1])
        await conn.execute(
            "DELETE FROM chunks WHERE document_id = %s AND tenant_id = %s",
            (document_id, doc.tenant_id),
        )
        async with conn.cursor() as chunk_cur:
            await chunk_cur.executemany(
                """
                INSERT INTO chunks (tenant_id, document_id, chunk_index, content, language,
                                    embedding, acl_groups, is_monetization_sensitive,
                                    is_legal_sensitive)
                VALUES (%s, %s, %s, %s, %s, %s::vector, %s, %s, %s)
                """,
                [
                    (
                        doc.tenant_id,
                        document_id,
                        index,
                        piece,
                        doc.language,
                        vector_literal(vector),
                        doc.acl_groups,
                        doc.is_monetization_sensitive,
                        doc.is_legal_sensitive,
                    )
                    for index, (piece, vector) in enumerate(zip(pieces, vectors, strict=True))
                ],
            )
    return IngestResult(
        document_id=str(document_id),
        status="created" if inserted else "updated",
        chunks=len(pieces),
    )
