"""CLI del Eval Gate: `python -m src.evals [--judge heuristic|llm] [--llm-provider ...]
[--embedder hashing|real]`.

Por defecto corre 100% offline (juez heurístico + LLM extractivo). Opciones con costo real:
- `--judge llm`: juez con `JUDGE_MODEL` (distinto de `LLM_MODEL`, con precio registrado) vía
  `JUDGE_PROVIDER`/`JUDGE_BASE_URL`/`JUDGE_API_KEY`, o heredando `LLM_PROVIDER` si es "inherit".
  Su salida se limita con `JUDGE_MAX_TOKENS`.
- `--llm-provider primary|fallback`: el agente usa SOLO ese proveedor (sin fallback), para
  comparar ambos con `--json-out`.
- `--case-delay-seconds N`: pausa entre casos para respetar cuotas RPM (capas gratuitas).
- `--embedder real`: embeddings del proveedor configurado (OpenAI / Google AI, 1536 dims) en vez
  del hash offline; el gate reprueba si `embeddings_degraded_count > 0`. Para la certificación
  semántica de Recall@5 con preguntas parafraseadas: `python -m src.evals.recall --embedder real`.

`LLM_TIER` se resuelve una vez al arrancar (`apply_llm_profile`).
"""

import argparse
import asyncio
import math
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from src.config import Settings
from src.evals.judge import HeuristicJudge, Judge, LLMJudge
from src.evals.recall import build_embedder
from src.evals.suite import cleanup_eval, run_suite
from src.llm.base import LLMCompleter
from src.llm.factory import (
    Role,
    apply_llm_profile,
    build_gateway,
    build_judge_gateway,
    missing_judge_settings,
)


def _build_judge(kind: str, settings: Settings, stack: AsyncExitStack) -> tuple[Judge, str]:
    if kind == "heuristic":
        return HeuristicJudge(), "heuristic"
    if missing_judge := missing_judge_settings(settings):
        raise SystemExit(f"--judge llm requiere: {', '.join(missing_judge).upper()}")
    if settings.judge_model == settings.llm_model:
        raise SystemExit("judge_model debe ser distinto del modelo evaluado (llm_model)")
    if settings.judge_model not in settings.effective_llm_prices:
        raise SystemExit(
            "judge_model necesita precio en LLM_PRICES_PER_MTOK o LLM_EXTRA_PRICES_PER_MTOK"
        )
    gateway = build_judge_gateway(settings, stack)
    return LLMJudge(gateway), f"llm:{settings.judge_model}"  # formato del reporte intacto


def _build_agent_llm(
    kind: str, settings: Settings, stack: AsyncExitStack
) -> tuple[LLMCompleter | None, str]:
    if kind == "offline":
        return None, "offline"
    role: Role = "primary" if kind == "primary" else "fallback"
    if missing := settings.missing_llm_settings(role=role):
        raise SystemExit(f"--llm-provider {kind} requiere: {', '.join(missing).upper()}")
    gateway = build_gateway(settings, stack, only=role)
    return gateway, kind


async def _main(args: argparse.Namespace) -> int:
    settings = apply_llm_profile(Settings())
    async with AsyncExitStack() as stack:
        judge, judge_name = _build_judge(args.judge, settings, stack)
        llm, llm_name = _build_agent_llm(args.llm_provider, settings, stack)
        embedder, embedder_name, close_embedder = build_embedder(args.embedder, settings)
        if close_embedder is not None:
            stack.push_async_callback(close_embedder)
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            os.environ.get("DATABASE_URL") or "dbname=whatsapp_rag", open=False
        )
        await pool.open(wait=True, timeout=10)
        redis: Redis = Redis.from_url(
            os.environ.get("EVAL_REDIS_URL") or "redis://localhost:6379/15", decode_responses=True
        )
        try:
            report = await run_suite(
                pool,
                redis,
                judge=judge,
                judge_name=judge_name,
                prefix=args.prefix,
                llm=llm,
                turn_budget_standard_seconds=settings.turn_budget_standard_seconds,
                turn_budget_agentic_seconds=settings.turn_budget_agentic_seconds,
                case_delay_seconds=args.case_delay_seconds,
                embedder=embedder,
                embedder_name=embedder_name,
            )
            output = report.model_dump_json(indent=2)
            print(output)
            if llm_name != "offline":
                print(f"agent_llm={llm_name}", file=sys.stderr)
            if args.json_out:
                await asyncio.to_thread(Path(args.json_out).write_text, output, encoding="utf-8")
            return 0 if report.all_passed else 1
        finally:
            await cleanup_eval(pool, redis, args.prefix)
            await redis.aclose()
            await pool.close()


def _non_negative_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("debe ser un número") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("debe ser un número finito >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Eval Gate (EDD) del bot RAG")
    parser.add_argument("--judge", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument(
        "--llm-provider", choices=["offline", "primary", "fallback"], default="offline"
    )
    parser.add_argument(
        "--embedder",
        choices=["hashing", "real"],
        default="hashing",
        help="hashing: offline (tests); real: proveedor configurado (certificación semántica)",
    )
    parser.add_argument("--prefix", default="eval_suite")
    parser.add_argument("--json-out", default=None)
    parser.add_argument(
        "--case-delay-seconds",
        type=_non_negative_float,
        default=0.0,
        help="pausa entre casos (s) para respetar cuotas RPM del tier gratuito",
    )
    return parser


def main() -> None:
    sys.exit(asyncio.run(_main(build_parser().parse_args())))


if __name__ == "__main__":
    main()
