"""Eval Gate de recuperación: Recall@K del retriever híbrido contra la base local.

`python -m src.evals.recall [--embedder hashing|real] [--dataset auto|synthetic|semantic]
[--query-delay-seconds N]`

- `hashing` (por defecto): embeddings deterministas sin red; dataset sintético (plumbing).
- `real`: embeddings del proveedor configurado (OpenAI / Google AI, 1536 dims) sobre el dataset
  semántico parafraseado. Es la certificación semántica: falla si `embeddings_degraded_count > 0`
  (algún embedding cayó en silencio a BM25) aunque el Recall@K alcance el objetivo.
"""

import argparse
import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.evals.dataset import EvalCase, build_cases, build_documents
from src.evals.semantic_dataset import build_semantic_cases, build_semantic_documents
from src.retrieval.embeddings import Embedder, HashingEmbedder, HttpEmbeddingClient
from src.retrieval.ingest import ingest_documents
from src.retrieval.search import (
    DEFAULT_RRF_LEXICAL_WEIGHT,
    DEFAULT_RRF_VECTOR_WEIGHT,
    search_with_status,
)
from src.schemas.retrieval import DocumentInput, SearchRequest

RECALL_TARGET = 0.90

EmbedderKind = Literal["hashing", "real"]
DatasetKind = Literal["synthetic", "semantic"]


class RecallReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: int
    cases: int
    hits: int
    recall_at_k: float
    target: float
    passed: bool
    misses: list[str]
    embedder: str = "hashing"
    dataset: str = "synthetic"
    embeddings_degraded_count: int = 0


def gate_passed(recall: float, target: float, degraded: int) -> bool:
    """Pasa solo si alcanza el objetivo SIN ninguna degradación silenciosa a BM25."""
    return recall >= target and degraded == 0


class DegradationCountingEmbedder:
    """Envoltorio que cuenta fallos del embedder (la búsqueda los degrada a léxico en silencio).

    Cuenta también cancelaciones por timeout del presupuesto de embeddings, y re-lanza siempre.
    """

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.dims = inner.dims
        self.failures = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            return await self._inner.embed(texts)
        except BaseException:
            self.failures += 1
            raise


async def run_recall_eval(
    pool: AsyncConnectionPool[Any],
    embedder: Embedder,
    tenant_id: str,
    *,
    k: int = 5,
    target: float = RECALL_TARGET,
    cases: list[EvalCase] | None = None,
    documents: list[DocumentInput] | None = None,
    embedder_name: str = "hashing",
    dataset_name: str = "synthetic",
    rrf_k: int = 10,
    rrf_vector_weight: float = DEFAULT_RRF_VECTOR_WEIGHT,
    rrf_lexical_weight: float = DEFAULT_RRF_LEXICAL_WEIGHT,
    query_delay_seconds: float = 0.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> RecallReport:
    """`query_delay_seconds > 0` espacia ingesta y consultas para no gatillar 429 en capas gratis.

    Con el valor por defecto (0.0) no se duerme nunca. `sleep` es inyectable para tests.
    """
    if not query_delay_seconds >= 0:  # también rechaza NaN
        raise ValueError("query_delay_seconds debe ser >= 0")
    # Una sola llamada `embed` en bloque (lotes de 64) en vez de una por documento: evita 429.
    await ingest_documents(
        pool, embedder, documents if documents is not None else build_documents(tenant_id)
    )
    if query_delay_seconds > 0:
        await sleep(query_delay_seconds)
    eval_cases = cases if cases is not None else build_cases()
    misses: list[str] = []
    hits = degraded = 0
    for index, case in enumerate(eval_cases):
        if index > 0 and query_delay_seconds > 0:
            await sleep(query_delay_seconds)
        outcome = await search_with_status(
            pool,
            embedder,
            SearchRequest(tenant_id=tenant_id, query=case.question, top_k=k),
            rrf_k=rrf_k,
            rrf_vector_weight=rrf_vector_weight,
            rrf_lexical_weight=rrf_lexical_weight,
        )
        degraded += int(outcome.degraded)
        if any(chunk.source_id == case.expected_source_id for chunk in outcome.chunks):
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
        passed=gate_passed(recall, target, degraded),
        misses=misses,
        embedder=embedder_name,
        dataset=dataset_name,
        embeddings_degraded_count=degraded,
    )


def build_embedder(
    kind: EmbedderKind, settings: Settings
) -> tuple[Embedder, str, Callable[[], Awaitable[None]] | None]:
    """(embedder, nombre para el reporte, cierre opcional). `real` exige credenciales."""
    if kind == "hashing":
        return HashingEmbedder(settings.embedding_dims), "hashing", None
    config = settings.resolve_embedding_config()
    if config.provider == "none":
        raise SystemExit(
            "--embedder real requiere EMBEDDING_API_KEY, OPENAI_API_KEY o GEMINI_API_KEY"
        )
    client = HttpEmbeddingClient.from_config(
        config,
        timeout_seconds=settings.embedding_timeout_seconds,
        max_attempts=settings.embedding_max_attempts,
        use_system_truststore=settings.embedding_use_system_truststore,
    )
    return client, f"real:{config.provider}:{config.model}", client.aclose


def resolve_dataset(kind: str, embedder: EmbedderKind) -> DatasetKind:
    if kind == "auto":
        return "semantic" if embedder == "real" else "synthetic"
    return "semantic" if kind == "semantic" else "synthetic"


def dataset_for(kind: DatasetKind, tenant: str) -> tuple[list[DocumentInput], list[EvalCase]]:
    if kind == "semantic":
        return build_semantic_documents(tenant), build_semantic_cases()
    return build_documents(tenant), build_cases()


def _non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"no es un número: {value!r}") from exc
    if not parsed >= 0:  # también rechaza NaN
        raise argparse.ArgumentTypeError(f"debe ser >= 0: {value!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Eval Gate de recuperación (Recall@K)")
    parser.add_argument("--embedder", choices=["hashing", "real"], default="hashing")
    parser.add_argument(
        "--dataset", choices=["auto", "synthetic", "semantic"], default="auto"
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--tenant", default="eval_recall")
    parser.add_argument(
        "--query-delay-seconds",
        type=_non_negative_float,
        default=0.0,
        help="Pausa (s) tras la ingesta y entre consultas para evitar 429 en capas gratuitas",
    )
    return parser


async def _main(args: argparse.Namespace) -> int:
    settings = Settings()
    embedder_kind: EmbedderKind = "real" if args.embedder == "real" else "hashing"
    dataset = resolve_dataset(args.dataset, embedder_kind)
    embedder, embedder_name, close = build_embedder(embedder_kind, settings)
    tenant = args.tenant
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        os.environ.get("DATABASE_URL") or "dbname=whatsapp_rag", open=False
    )
    await pool.open(wait=True, timeout=10)
    try:
        documents, cases = dataset_for(dataset, tenant)
        report = await run_recall_eval(
            pool,
            embedder,
            tenant,
            k=args.k,
            cases=cases,
            documents=documents,
            embedder_name=embedder_name,
            dataset_name=dataset,
            rrf_k=settings.rrf_k,
            rrf_vector_weight=settings.rrf_vector_weight,
            rrf_lexical_weight=settings.rrf_lexical_weight,
            query_delay_seconds=args.query_delay_seconds,
        )
        print(report.model_dump_json(indent=2))
        return 0 if report.passed else 1
    finally:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
        await pool.close()
        if close is not None:
            await close()


def main() -> None:
    sys.exit(asyncio.run(_main(build_parser().parse_args())))


if __name__ == "__main__":
    main()
