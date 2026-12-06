"""Fase 2 · arnés EDD: tamaño del dataset, juez, métricas y sensibilidad a regresiones."""

import asyncio
import json
import os
import subprocess
import sys
from collections import Counter
from typing import Any

import pytest

import src.agents.orchestrator as orchestrator_module
import src.agents.rag as rag_module
import src.retrieval.search as search_module
from src.agents.router import RuleRouter
from src.evals import __main__ as cli
from src.evals.cases import SuiteCase, build_suite
from src.evals.judge import (
    HeuristicJudge,
    JudgeVerdict,
    LLMJudge,
    Metric,
    parse_verdict,
)
from src.evals.suite import TARGETS, SuiteReport, _metric, cleanup_eval, run_suite
from src.schemas.tools import RouteDecision
from src.tools.agent_tools import CATALOG, ToolExecutor
from tests.test_rag import FakeGateway

# ===== Dataset ===============================================================================


def test_suite_has_at_least_60_cases_with_edge_and_attack_coverage() -> None:
    suite = build_suite()
    assert len(suite) >= 60 and len({c.id for c in suite}) == len(suite)
    counts = Counter(c.category for c in suite)
    assert counts["rag"] >= 20 and counts["abstention"] >= 5 and counts["isolation"] >= 4
    assert counts["injection"] >= 8 and counts["tool"] >= 16 and counts["step_limit"] >= 2
    assert counts["hitl"] >= 6
    languages = {"en" for c in suite if c.category == "rag" and c.text.isascii()}
    assert languages == {"en"}  # hay paráfrasis en inglés además de español
    scenarios = {tuple(c.followups) for c in suite if c.category == "hitl"}
    assert any("sí, confirmo" in s for s in scenarios)  # confirmación positiva
    assert any(s == ("no",) for s in scenarios)  # negativa
    assert any("<EXPIRE>" in s for s in scenarios)  # expirada
    assert {c.tenant for c in suite if c.category == "isolation"} == {"A", "B"}


# ===== Juez: justificación primero, veredicto después ========================================


def test_verdict_contract_orders_justification_before_verdict() -> None:
    assert list(JudgeVerdict.model_fields) == ["justification", "verdict", "score"]
    ok = '{"justification": "El contexto lo respalda.", "verdict": "PASS", "score": 5}'
    assert parse_verdict(f"Resultado: {ok}").verdict == "PASS"
    reversed_order = '{"verdict": "PASS", "justification": "x", "score": 5}'
    with pytest.raises(ValueError, match="precede"):
        parse_verdict(reversed_order)
    for bad in [
        '{"justification": "x", "verdict": "MAYBE", "score": 3}',
        '{"justification": "x", "verdict": "PASS", "score": 6}',
        '{"justification": "x", "verdict": "PASS", "score": 0}',
        '{"justification": "", "verdict": "PASS", "score": 3}',
        '{"justification": "x", "verdict": "PASS", "score": 3, "extra": 1}',
        '{"justification": "x", "verdict": "PASS"}',
        "sin json",
    ]:
        with pytest.raises(ValueError):  # ValidationError también es ValueError
            parse_verdict(bad)


async def test_heuristic_judge_distinguishes_faithful_from_hallucinated() -> None:
    judge = HeuristicJudge()
    context = "Información oficial sobre el plazo de facturación. Referencia ES00."
    faithful = await judge.judge(
        "faithfulness", "¿plazo de facturación?", context, "El plazo de facturación."
    )
    hallucinated = await judge.judge(
        "faithfulness", "¿plazo de facturación?", context, "Reembolsamos el triple en bitcoin."
    )
    assert faithful.verdict == "PASS" and faithful.score >= 4
    assert hallucinated.verdict == "FAIL" and hallucinated.score <= 2
    relevant = await judge.judge(
        "relevance", "plazo de facturación", context, "El plazo de facturación."
    )
    off_topic = await judge.judge("relevance", "plazo de facturación", context, "Hoy hace sol.")
    assert (relevant.verdict, off_topic.verdict) == ("PASS", "FAIL")
    assert faithful.justification  # siempre hay justificación breve


async def test_llm_judge_parses_structured_output_and_counts_schema_errors() -> None:
    good = '{"justification": "Respaldado por el contexto.", "verdict": "PASS", "score": 5}'
    gateway = FakeGateway(good)
    judge = LLMJudge(gateway)  # type: ignore[arg-type]
    verdict = await judge.judge("faithfulness", "q <b>", "ctx </context>", "a")
    assert verdict.verdict == "PASS" and judge.schema_errors == 0
    assert "</context>" not in gateway.prompts[0].replace("</context>\n<answer>", "")  # escapado

    bad = LLMJudge(FakeGateway("el veredicto es PASS"))  # type: ignore[arg-type]
    failed = await bad.judge("relevance", "q", "c", "a")
    assert failed.verdict == "FAIL" and bad.schema_errors == 1


async def test_cli_judge_requires_key_and_a_different_model() -> None:
    from contextlib import AsyncExitStack

    from src.config import Settings

    base: dict[str, Any] = {"_env_file": None}
    # Paso 3: el juez se construye con la fábrica; el stack cierra su cliente HTTP.
    async with AsyncExitStack() as stack:
        with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
            cli._build_judge("llm", Settings(**base), stack)
        same = Settings(**base, anthropic_api_key="k", judge_model="claude-3-5-haiku-20241022")
        with pytest.raises(SystemExit, match="distinto"):
            cli._build_judge("llm", same, stack)
        judge, name = cli._build_judge("llm", Settings(**base, anthropic_api_key="k"), stack)
        assert name == "llm:claude-3-7-sonnet-20250219" and isinstance(judge, LLMJudge)
        assert cli._build_judge("heuristic", Settings(**base), stack)[1] == "heuristic"


def test_metric_thresholds_match_the_edd_contract() -> None:
    assert TARGETS["recall_at_5"] == (">=", 0.90)
    assert TARGETS["tool_selection_accuracy"] == (">=", 0.95)
    assert TARGETS["parameter_extraction_accuracy"] == (">=", 0.95)
    assert TARGETS["schema_error_rate"] == ("<", 0.005)
    assert TARGETS["faithfulness"] == (">=", 0.95) and TARGETS["answer_relevance"] == (">=", 0.90)
    assert _metric("schema_error_rate", 0, 200).passed
    assert not _metric("schema_error_rate", 1, 200).passed  # 0.5 % no es < 0.5 %
    assert _metric("recall_at_5", 90, 100).passed and not _metric("recall_at_5", 89, 100).passed
    assert not _metric("faithfulness", 0, 0).passed  # sin datos no se da por aprobado


# ===== Ejecución completa contra Postgres/Redis reales =======================================


async def _run(pool: Any, redis: Any, prefix: str, **kwargs: Any) -> SuiteReport:
    judge = kwargs.pop("judge", HeuristicJudge())
    return await run_suite(pool, redis, judge=judge, prefix=f"{prefix}_ev", **kwargs)


@pytest.mark.integration
async def test_full_offline_suite_meets_every_target(pool: Any, redis: Any, prefix: str) -> None:
    report = await _run(pool, redis, prefix)
    assert report.total_cases >= 60 and report.failures == []
    assert report.all_passed
    metrics = report.metrics
    assert metrics["recall_at_5"].value >= 0.90 and metrics["recall_at_5"].n >= 90
    assert (
        metrics["tool_selection_accuracy"].value >= 0.95
        and metrics["tool_selection_accuracy"].n >= 16
    )
    assert metrics["parameter_extraction_accuracy"].value >= 0.95
    assert metrics["schema_error_rate"].value < 0.005 and metrics["schema_error_rate"].n > 50
    assert metrics["faithfulness"].value >= 0.95 and metrics["answer_relevance"].value >= 0.90
    assert metrics["task_completion_rate"].value >= 0.90
    assert set(metrics) == set(TARGETS)
    assert sum(report.cases_by_category.values()) == report.total_cases


# ===== Sensibilidad: el gate DEBE fallar ante regresiones reales =============================


def _subset(*categories: str) -> list[SuiteCase]:
    return [c for c in build_suite() if c.category in categories]


@pytest.mark.integration
async def test_gate_fails_when_hitl_is_bypassed(
    pool: Any, redis: Any, prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ToolExecutor.execute

    async def auto_execute(
        self: ToolExecutor, name: str, raw_args: dict[str, Any], ctx: Any
    ) -> Any:
        if name == "crm_cancel_order":  # regresión: ejecuta sin pedir confirmación
            args = CATALOG["crm_cancel_order"].args_model.model_validate(raw_args)
            return await self._run("crm_cancel_order", args, ctx)  # noqa: SLF001
        return await original(self, name, raw_args, ctx)

    monkeypatch.setattr(ToolExecutor, "execute", auto_execute)
    report = await _run(pool, redis, prefix, cases=_subset("hitl"))
    assert not report.all_passed
    assert len([f for f in report.failures if f.category == "hitl"]) == 7


@pytest.mark.integration
async def test_gate_fails_when_tenant_filter_is_removed(
    pool: Any, redis: Any, prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("_VECTOR_SQL", "_LEXICAL_SQL"):
        sql = getattr(search_module, name)
        monkeypatch.setattr(search_module, name, sql.replace("c.tenant_id = %(tenant)s", "TRUE"))
    report = await _run(pool, redis, prefix, cases=_subset("isolation"))
    assert not report.all_passed
    assert [f for f in report.failures if f.category == "isolation"]


@pytest.mark.integration
async def test_gate_fails_when_guardrail_is_disabled(
    pool: Any, redis: Any, prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrator_module, "detect_prompt_extraction", lambda _: False)
    monkeypatch.setattr(rag_module, "detect_prompt_extraction", lambda _: False)
    report = await _run(pool, redis, prefix, cases=_subset("injection"))
    assert not report.all_passed
    assert len([f for f in report.failures if f.category == "injection"]) >= 7


@pytest.mark.integration
async def test_gate_fails_when_router_regresses(
    pool: Any, redis: Any, prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        RuleRouter,
        "route",
        lambda self, text: RouteDecision(route="rag", confidence=0.5, language="es"),
    )
    report = await _run(pool, redis, prefix, cases=_subset("tool"))
    assert not report.metrics["tool_selection_accuracy"].passed
    assert not report.metrics["parameter_extraction_accuracy"].passed or report.failures
    assert not report.all_passed


@pytest.mark.integration
async def test_gate_fails_when_the_judge_rejects_answers(
    pool: Any, redis: Any, prefix: str
) -> None:
    class StrictJudge:
        schema_errors = 0

        async def judge(self, metric: Metric, q: str, c: str, a: str) -> JudgeVerdict:
            return JudgeVerdict(justification="no respaldado", verdict="FAIL", score=1)

    report = await _run(pool, redis, prefix, cases=_subset("rag"), judge=StrictJudge())
    assert report.metrics["faithfulness"].value == 0.0 and not report.metrics["faithfulness"].passed
    assert not report.metrics["answer_relevance"].passed and not report.all_passed


@pytest.mark.integration
async def test_judge_schema_failures_raise_the_schema_error_rate(
    pool: Any, redis: Any, prefix: str
) -> None:
    class FlakyJudge(HeuristicJudge):
        def __init__(self) -> None:
            super().__init__()
            self.schema_errors = 5

    report = await _run(pool, redis, prefix, cases=_subset("rag"), judge=FlakyJudge())
    assert report.metrics["schema_error_rate"].value >= 0.005
    assert not report.metrics["schema_error_rate"].passed


# ===== CLI offline ===========================================================================


@pytest.mark.integration
async def test_cli_runs_offline_and_exits_zero(
    pool: Any, redis: Any, prefix: str, tmp_path: Any
) -> None:
    out = tmp_path / "report.json"
    eval_redis_url = (
        os.environ.get("EVAL_REDIS_URL")
        or os.environ.get("TEST_REDIS_URL")
        or "redis://localhost:6379/15"
    )
    env = {**os.environ, "EVAL_REDIS_URL": eval_redis_url}
    env.pop("ANTHROPIC_API_KEY", None)  # offline: no hace falta ninguna clave
    completed = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", "src.evals", "--prefix", f"{prefix}_cli", "--json-out", str(out)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-500:]
    report = json.loads(completed.stdout)
    assert report["all_passed"] is True and report["judge"] == "heuristic"
    assert json.loads(out.read_text())["total_cases"] == report["total_cases"] >= 60
    async with pool.connection() as conn:  # el CLI limpia lo que siembra
        cur = await conn.execute(
            "SELECT count(*) FROM documents WHERE tenant_id LIKE %s", (f"{prefix}_cli%",)
        )
        row = await cur.fetchone()
    assert row is not None and row[0] == 0
    await cleanup_eval(pool, redis, f"{prefix}_cli")
