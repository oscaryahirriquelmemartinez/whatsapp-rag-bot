"""Eval Gate inicial: Recall@K del retriever híbrido contra la base local, sin APIs de pago."""

import asyncio
import os
from typing import Any

from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict

from src.evals.dataset import EvalCase, build_cases, build_documents
from src.retrieval.embeddings import Embedder, HashingEmbedder
from src.retrieval.ingest import ingest_document
from src.retrieval.search import hybrid_search
from src.schemas.retrieval import SearchRequest

RECALL_TARGET = 0.90


class RecallReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: int
    cases: int
    hits: int
    recall_at_k: float
    target: float
    passed: bool
    misses: list[str]


async def run_recall_eval(
    pool: AsyncConnectionPool[Any],
    embedder: Embedder,
    tenant_id: str,
    *,
    k: int = 5,
    target: float = RECALL_TARGET,
    cases: list[EvalCase] | None = None,
) -> RecallReport:
    for doc in build_documents(tenant_id):
        await ingest_document(pool, embedder, doc)
    eval_cases = cases if cases is not None else build_cases()
    misses: list[str] = []
    hits = 0
    for case in eval_cases:
        results = await hybrid_search(
            pool, embedder, SearchRequest(tenant_id=tenant_id, query=case.question, top_k=k)
        )
        if any(chunk.source_id == case.expected_source_id for chunk in results):
            hits += 1
        else:
            misses.append(case.question)
    recall = hits / len(eval_cases) if eval_cases else 0.0
    return RecallReport(
        k=k,
        cases=len(eval_cases),
        hits=hits,
        recall_at_k=round(recall, 4),
        target=target,
        passed=recall >= target,
        misses=misses,
    )


async def _main() -> int:
    tenant = "eval_recall"
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        os.environ.get("DATABASE_URL") or "dbname=whatsapp_rag", open=False
    )
    await pool.open(wait=True, timeout=10)
    try:
        report = await run_recall_eval(pool, HashingEmbedder(), tenant)
        print(report.model_dump_json(indent=2))
        return 0 if report.passed else 1
    finally:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
        await pool.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
