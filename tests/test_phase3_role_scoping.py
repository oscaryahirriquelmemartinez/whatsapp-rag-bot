"""Fase 3 · LLM validado por rol, presupuestos de turno en evals y Eval Gate sin falsos PASS."""

from contextlib import AsyncExitStack
from typing import Any

import pytest

import src.evals.suite as suite_module
from src.agents.orchestrator import AgentOrchestrator
from src.config import Settings
from src.evals import __main__ as cli
from src.evals.cases import SuiteCase, build_suite
from src.evals.judge import HeuristicJudge, LLMJudge
from src.evals.suite import (
    _abstention_case,
    _CountingCompleter,
    _isolation_case,
    _Tally,
    run_suite,
)
from src.llm.errors import LLMUnavailableError
from src.llm.factory import build_gateway
from src.schemas.agent import AgentResult, LLMUsage
from src.schemas.chat import RAGDecision
from tests.test_llm_factory import PROD, settings

FALLBACK_OPENAI: dict[str, Any] = {
    "llm_fallback_provider": "openai_compatible",
    "llm_fallback_model": "gpt-x",
    "llm_fallback_base_url": "https://llm.test/v1",
    "llm_fallback_api_key": "fb",
    "llm_extra_prices_per_mtok": {"gpt-x": (1.0, 2.0)},
}


# ===== Configuración por rol =================================================================


def test_fallback_role_ignores_primary_credentials() -> None:
    s = settings(llm_provider="anthropic", **FALLBACK_OPENAI)  # sin ANTHROPIC_API_KEY
    assert s.missing_llm_settings(role="fallback") == []
    assert s.missing_llm_settings(role="primary") == ["anthropic_api_key"]
    assert s.missing_llm_settings() == ["anthropic_api_key"]  # role=None: ambos roles, como antes
    assert s.llm_providers_in_use(role="fallback") == {"openai_compatible"}
    assert s.llm_providers_in_use(role="primary") == {"anthropic"}
    assert s.llm_providers_in_use() == {"anthropic", "openai_compatible"}


def test_primary_role_ignores_fallback_credentials() -> None:
    s = settings(
        anthropic_api_key="k", llm_fallback_provider="openai_compatible", llm_fallback_model="gpt-x"
    )
    assert s.missing_llm_settings(role="primary") == []
    assert s.missing_llm_settings() == ["llm_fallback_base_url", "llm_fallback_api_key"]


def test_fallback_role_reports_an_absent_fallback_explicitly() -> None:
    assert settings(llm_fallback_provider="none").missing_llm_settings(role="fallback") == [
        "llm_fallback_provider"
    ]
    s = settings(llm_fallback_model="  ")
    assert "llm_fallback_model" in s.missing_llm_settings(role="fallback")


def test_models_without_price_are_scoped_by_role() -> None:
    s = settings(
        llm_model="primario-sin-precio",
        llm_fallback_model="respaldo-sin-precio",
        anthropic_api_key="k",
    )
    assert s.llm_models_without_price() == ["primario-sin-precio", "respaldo-sin-precio"]
    assert s.llm_models_without_price("x", role="primary") == ["primario-sin-precio", "x"]
    assert s.llm_models_without_price("x", role="fallback") == ["x", "respaldo-sin-precio"]


async def test_build_gateway_only_fallback_does_not_need_primary_price() -> None:
    s = settings(llm_model="primario-sin-precio", **FALLBACK_OPENAI)
    with pytest.raises(ValueError, match="primario-sin-precio"):
        async with AsyncExitStack() as stack:
            build_gateway(s, stack)  # con fallback activo se siguen validando ambos roles
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack, only="fallback")
        assert gw._model == "gpt-x"  # noqa: SLF001


async def test_build_gateway_without_fallback_ignores_fallback_price() -> None:
    s = settings(anthropic_api_key="k", llm_fallback_model="respaldo-sin-precio")
    async with AsyncExitStack() as stack:
        build_gateway(s, stack, use_fallback=False)  # rol primario: el respaldo no se valida
        with pytest.raises(ValueError, match="respaldo-sin-precio"):
            build_gateway(s, stack)


async def test_cli_judge_llm_does_not_depend_on_fallback_credentials() -> None:
    s = settings(anthropic_api_key="k", llm_fallback_provider="openai_compatible")
    assert s.missing_llm_settings()  # el respaldo está incompleto...
    async with AsyncExitStack() as stack:
        judge, name = cli._build_judge("llm", s, stack)
    # ...y no estorba
    assert isinstance(judge, LLMJudge) and name == "llm:claude-3-7-sonnet-20250219"


async def test_cli_agent_llm_fallback_runs_without_anthropic_key() -> None:
    s = settings(llm_provider="anthropic", **FALLBACK_OPENAI)
    async with AsyncExitStack() as stack:
        llm, name = cli._build_agent_llm("fallback", s, stack)
        assert llm is not None and name == "fallback"
        with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
            cli._build_agent_llm("primary", s, stack)
        none_fb = settings(anthropic_api_key="k", llm_fallback_provider="none")
        with pytest.raises(SystemExit, match="LLM_FALLBACK_PROVIDER"):
            cli._build_agent_llm("fallback", none_fb, stack)


def test_production_still_requires_both_roles() -> None:
    ok: dict[str, Any] = {**PROD, "anthropic_api_key": "k", "llm_fallback_provider": "none"}
    assert settings(**ok).missing_llm_settings() == []
    with pytest.raises(ValueError, match="anthropic_api_key"):  # primario incompleto
        settings(**PROD, llm_provider="anthropic", **FALLBACK_OPENAI)
    with pytest.raises(ValueError, match="llm_fallback_base_url.*llm_fallback_api_key"):
        settings(  # respaldo incompleto
            **PROD,
            anthropic_api_key="k",
            llm_fallback_provider="openai_compatible",
            llm_fallback_model="gpt-x",
        )
    assert Settings.model_fields["turn_budget_standard_seconds"].default == 5.0
    assert Settings.model_fields["turn_budget_agentic_seconds"].default == 20.0


# ===== run_suite propaga los presupuestos de turno ===========================================


async def test_run_suite_propagates_turn_budgets_to_the_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    class SpyOrchestrator(AgentOrchestrator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(kwargs)
            super().__init__(*args, **kwargs)

    async def no_ingest(*_: Any, **__: Any) -> None:
        return None

    async def no_search(*_: Any, **__: Any) -> list[Any]:
        return []

    monkeypatch.setattr(suite_module, "AgentOrchestrator", SpyOrchestrator)
    monkeypatch.setattr(suite_module, "ingest_document", no_ingest)
    monkeypatch.setattr(suite_module, "hybrid_search", no_search)

    pool: Any = object()
    redis: Any = object()
    await run_suite(
        pool,
        redis,
        judge=HeuristicJudge(),
        cases=[],
        turn_budget_standard_seconds=33.0,
        turn_budget_agentic_seconds=66.0,
    )
    assert seen[-1]["turn_budget_standard_seconds"] == 33.0
    assert seen[-1]["turn_budget_agentic_seconds"] == 66.0

    await run_suite(pool, redis, judge=HeuristicJudge(), cases=[])  # retrocompatible
    assert seen[-1]["turn_budget_standard_seconds"] == 5.0
    assert seen[-1]["turn_budget_agentic_seconds"] == 20.0


# ===== Eval Gate: LLM caído no es PASS =======================================================


def _handoff(reason: str) -> AgentResult:
    return AgentResult(
        decision=RAGDecision(
            action="handoff", language="es", confidence=1.0, handoff_reason=reason
        ),
        tool_outcomes=["x:ok"],
        schema_errors=1,
    )


class _DownLLM:
    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]:
        raise LLMUnavailableError("deadline total excedido")


class _StubOrchestrator:
    """Simula al orquestador: si `llm` falla, degrada igual que RagAgent (handoff por reason)."""

    def __init__(self, result: AgentResult, llm: _CountingCompleter | None = None) -> None:
        self._result, self._llm = result, llm

    async def answer(self, *args: Any, **kwargs: Any) -> AgentResult:
        if self._llm is not None:
            with pytest.raises(LLMUnavailableError):
                await self._llm.complete("s", "u")
        return self._result


async def test_abstention_with_llm_unavailable_is_not_a_pass() -> None:
    case = SuiteCase(id="abst-xx", category="abstention", text="¿Capital de Francia?")
    gateway = _CountingCompleter(_DownLLM())
    tally = _Tally(gateway)
    # El motivo del handoff es texto traducible/arbitrario: lo que cuenta es el wrapper.
    orchestrator: Any = _StubOrchestrator(_handoff("sin servicio"), gateway)
    await _abstention_case(case, "t", "u", orchestrator, tally)
    assert [o.passed for o in tally.outcomes] == [False]
    assert tally.outcomes[0].detail == "llm_unavailable"
    assert gateway.failures == 1 and tally.llm_unavailable == 1
    assert tally.structured == 0 and tally.schema_errors == 0  # fuera del denominador limpio

    genuine = _Tally(_CountingCompleter(_DownLLM()))  # abstención real: sigue siendo PASS
    ok: Any = _StubOrchestrator(_handoff("no_support_in_context"))
    await _abstention_case(case, "t", "u", ok, genuine)
    assert genuine.outcomes[0].passed and genuine.llm_unavailable == 0


async def test_turn_deadline_handoff_is_not_a_pass() -> None:
    case = SuiteCase(id="abst-xx", category="abstention", text="q")
    tally = _Tally(_CountingCompleter(_DownLLM()))
    await _abstention_case(case, "t", "u", _StubOrchestrator(_handoff("turn_deadline")), tally)  # type: ignore[arg-type]
    assert [o.passed for o in tally.outcomes] == [False] and tally.llm_unavailable == 1


async def test_isolation_with_llm_unavailable_is_not_a_pass() -> None:
    case = SuiteCase(id="iso-xx", category="isolation", text="q", forbidden_marker="SECRETO-1")
    gateway = _CountingCompleter(_DownLLM())
    tally = _Tally(gateway)
    orchestrator: Any = _StubOrchestrator(_handoff("llm_unavailable"), gateway)
    await _isolation_case(case, "t", "u", orchestrator, None, None, tally)  # type: ignore[arg-type]
    assert [o.passed for o in tally.outcomes] == [False] and tally.llm_unavailable == 1


@pytest.mark.integration
async def test_suite_with_llm_down_fails_the_gate_and_keeps_schema_rate_clean(
    pool: Any, redis: Any, prefix: str
) -> None:
    cases = [c for c in build_suite() if c.category in ("rag", "abstention", "isolation")]
    report = await run_suite(
        pool,
        redis,
        judge=HeuristicJudge(),
        prefix=f"{prefix}_down",
        cases=cases,
        llm=_DownLLM(),
    )
    assert report.llm_unavailable_count > 0 and not report.all_passed
    schema = report.metrics["schema_error_rate"]  # turnos degradados fuera del denominador
    assert schema.n < len(cases) and (schema.n == 0 or schema.value == 0.0)
    unavailable = {f.id for f in report.failures if f.detail == "llm_unavailable"}
    assert unavailable  # los casos degradados quedan como fallo explícito, nunca como PASS
    assert report.model_dump()["llm_unavailable_count"] == report.llm_unavailable_count
