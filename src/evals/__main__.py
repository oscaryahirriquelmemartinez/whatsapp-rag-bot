"""CLI del Eval Gate: `python -m src.evals [--judge heuristic|llm]`.

Por defecto corre 100% offline (juez heurístico). `--judge llm` usa la API real y exige
ANTHROPIC_API_KEY y un `judge_model` distinto del modelo evaluado.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from src.agents.llm import AnthropicBackend, LLMGateway
from src.config import Settings
from src.evals.judge import HeuristicJudge, Judge, LLMJudge
from src.evals.suite import cleanup_eval, run_suite


def _build_judge(kind: str, settings: Settings) -> tuple[Judge, str]:
    if kind == "heuristic":
        return HeuristicJudge(), "heuristic"
    key = settings.anthropic_api_key.get_secret_value()
    if not key:
        raise SystemExit("--judge llm requiere ANTHROPIC_API_KEY")
    if settings.judge_model == settings.llm_model:
        raise SystemExit("judge_model debe ser distinto del modelo evaluado (llm_model)")
    gateway = LLMGateway(
        AnthropicBackend(key),
        model=settings.judge_model,
        fallback_model=None,
        prices_per_mtok=settings.llm_prices_per_mtok,
        max_tokens=512,
        timeout_seconds=settings.llm_timeout_seconds,
        effort="low",
        total_timeout_seconds=settings.llm_total_timeout_seconds,
    )
    return LLMJudge(gateway), f"llm:{settings.judge_model}"


async def _main(args: argparse.Namespace) -> int:
    settings = Settings()
    judge, judge_name = _build_judge(args.judge, settings)
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        os.environ.get("DATABASE_URL") or "dbname=whatsapp_rag", open=False
    )
    await pool.open(wait=True, timeout=10)
    redis: Redis = Redis.from_url(
        os.environ.get("EVAL_REDIS_URL") or "redis://localhost:6379/15", decode_responses=True
    )
    try:
        report = await run_suite(
            pool, redis, judge=judge, judge_name=judge_name, prefix=args.prefix
        )
        output = report.model_dump_json(indent=2)
        print(output)
        if args.json_out:
            await asyncio.to_thread(Path(args.json_out).write_text, output, encoding="utf-8")
        return 0 if report.all_passed else 1
    finally:
        await cleanup_eval(pool, redis, args.prefix)
        await redis.aclose()
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval Gate (EDD) del bot RAG")
    parser.add_argument("--judge", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument("--prefix", default="eval_suite")
    parser.add_argument("--json-out", default=None)
    sys.exit(asyncio.run(_main(parser.parse_args())))


if __name__ == "__main__":
    main()
