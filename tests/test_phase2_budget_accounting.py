"""Contabilidad de gasto del planificador LLM, degradación por presupuesto y redacción en logs."""

import asyncio
import json
import logging
from typing import Any

import pytest

from src.agents.budget import BudgetTracker
from src.agents.llm import LLMUnavailableError
from src.agents.orchestrator import AgentOrchestrator
from src.agents.router import RuleRouter
from src.agents.tool_loop import LLMPlanner, LoopState, ToolLoop
from src.observability.logging import JsonFormatter, is_sensitive_key
from src.schemas.agent import LLMUsage
from src.schemas.tools import PlannerStep, RouteDecision, ToolContext, ToolResult

DAY = "2026-12-07"


class MemoryStore:
    """Doble en memoria de `SessionStore` (solo lo que usa BudgetTracker)."""

    def __init__(self, spent: float = 0.0) -> None:
        self.spent = spent

    async def get_spend(self, day: str) -> float:
        return self.spent

    async def add_spend(self, day: str, usd: float) -> float:
        self.spent += usd
        return self.spent

    async def mark_alert_sent(self, day: str) -> bool:
        return False


def tracker(store: MemoryStore, budget: float = 1.0) -> BudgetTracker:
    return BudgetTracker(store, daily_budget_usd=budget, today=lambda: DAY)  # type: ignore[arg-type]


def usage(cost: float) -> LLMUsage:
    return LLMUsage(model="main", input_tokens=10, output_tokens=5, cost_usd=cost)


class ScriptedGateway:
    """Devuelve (texto, usage) por llamada; `hang` cuelga; una excepción se lanza."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls = 0

    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]:
        self.calls += 1
        item = self.script.pop(0)
        if item == "hang":
            await asyncio.sleep(30)
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[no-any-return]


class StubExecutor:
    async def execute(self, tool: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(tool=tool, status="ok", data={"human_available": True})  # type: ignore[arg-type]


def decision() -> RouteDecision:
    return RouteDecision(route="agentic", confidence=0.7, language="es")


def state() -> LoopState:
    return LoopState(ctx=ToolContext(tenant_id="t", user_id="u"), text="hola", route=decision())


def orchestrator(
    store: MemoryStore, gateway: ScriptedGateway | None, *, budget: float = 1.0, turn: float = 5.0
) -> AgentOrchestrator:
    return AgentOrchestrator(
        None,  # type: ignore[arg-type]
        RuleRouter(agentic_enabled=True),
        StubExecutor(),  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        turn_budget_agentic_seconds=turn,
        llm_planner=LLMPlanner(gateway) if gateway else None,  # type: ignore[arg-type]
        budget=tracker(store, budget),
    )


# ===== (a) El gasto del LLMPlanner se registra incluso ante TimeoutError ======================

STEP = json.dumps({"kind": "tool", "tool": "check_business_hours", "args": {}})


async def test_planner_keeps_usage_even_when_validation_fails() -> None:
    st = state()
    gateway = ScriptedGateway(("no es json", usage(0.02)))
    with pytest.raises(Exception, match="PlannerSchemaError|sin JSON"):
        await LLMPlanner(gateway).next_step(st, 5.0)  # type: ignore[arg-type]
    assert [u.cost_usd for u in st.usages] == [0.02]


async def test_planner_captures_wasted_cost_of_unavailable_gateway() -> None:
    st = state()
    gateway = ScriptedGateway(LLMUnavailableError("fallaron", 0.03))
    step = await LLMPlanner(gateway).next_step(st, 5.0)  # type: ignore[arg-type]
    assert step.kind == "finish"
    assert [u.cost_usd for u in st.usages] == [0.03]


async def test_timeout_does_not_lose_spend_billed_in_previous_steps() -> None:
    store = MemoryStore()
    gateway = ScriptedGateway((STEP, usage(0.05)), "hang")  # paso 1 facturado, paso 2 cuelga
    orch = orchestrator(store, gateway, turn=0.3)
    result = await orch._run_tools(decision(), "hola", ToolContext(tenant_id="t", user_id="u"))  # noqa: SLF001
    assert result.decision.handoff_reason == "turn_deadline"
    assert result.tool_outcomes == ["check_business_hours:ok"]
    assert store.spent == pytest.approx(0.05)  # el gasto del paso 1 sí quedó registrado


async def test_each_usage_is_recorded_once_on_success() -> None:
    store = MemoryStore()
    finish = json.dumps({"kind": "finish"})
    gateway = ScriptedGateway((STEP, usage(0.05)), (finish, usage(0.02)))
    orch = orchestrator(store, gateway)
    result = await orch._run_tools(decision(), "hola", ToolContext(tenant_id="t", user_id="u"))  # noqa: SLF001
    assert result.tool_steps == 1
    assert store.spent == pytest.approx(0.07)


# ===== (b) Presupuesto diario agotado: degrada al RulePlanner =================================


async def test_exhausted_daily_budget_degrades_to_rule_planner() -> None:
    store = MemoryStore(spent=1.0)  # = presupuesto diario
    gateway = ScriptedGateway(("{}", usage(1.0)))
    orch = orchestrator(store, gateway, budget=1.0)
    route = RouteDecision(
        route="agentic", confidence=0.7, language="es", intents=["business_hours"]
    )
    result = await orch._run_tools(route, "horario", ToolContext(tenant_id="t", user_id="u"))  # noqa: SLF001
    assert gateway.calls == 0  # el LLM ni se tocó
    assert result.tool_outcomes == ["check_business_hours:ok"]  # lo resolvió el RulePlanner
    assert store.spent == 1.0


async def test_available_budget_uses_the_llm_planner() -> None:
    store = MemoryStore(spent=0.1)
    gateway = ScriptedGateway((json.dumps({"kind": "finish"}), usage(0.01)))
    orch = orchestrator(store, gateway, budget=1.0)
    await orch._run_tools(decision(), "hola", ToolContext(tenant_id="t", user_id="u"))  # noqa: SLF001
    assert gateway.calls == 1


# ===== Deadline decreciente en ToolLoop.run ===================================================


async def test_tool_loop_passes_a_shrinking_deadline_to_the_planner() -> None:
    seen: list[float] = []

    class Slowish:
        async def next_step(self, st: LoopState, budget_seconds: float) -> PlannerStep:
            seen.append(budget_seconds)
            await asyncio.sleep(0.15)
            if len(seen) >= 3:
                return PlannerStep(kind="finish")
            return PlannerStep(kind="tool", tool="check_business_hours", args={})

    loop = ToolLoop(StubExecutor(), max_tool_steps=5)  # type: ignore[arg-type]
    await loop.run(state(), Slowish(), budget_seconds=2.0)
    assert seen[0] <= 2.0 and seen[0] > seen[1] > seen[2]
    assert seen[0] - seen[2] >= 0.25  # descontó el tiempo consumido


async def test_tool_loop_remaining_budget_has_a_floor() -> None:
    seen: list[float] = []

    class Late:
        async def next_step(self, st: LoopState, budget_seconds: float) -> PlannerStep:
            seen.append(budget_seconds)
            return PlannerStep(kind="finish")

    await ToolLoop(StubExecutor()).run(state(), Late(), budget_seconds=0.0)  # type: ignore[arg-type]
    assert seen == [0.1]


# ===== (c) Redacción en logs: allowlist explícita de métricas LLM =============================


def render(**extra: Any) -> dict[str, Any]:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "evento", (), None)
    for key, value in extra.items():
        setattr(record, key, value)
    payload: dict[str, Any] = json.loads(JsonFormatter().format(record))
    return payload


def test_numeric_secrets_with_token_in_key_are_redacted() -> None:
    payload = render(otp_token=482910, whatsapp_verify_token=123456, tokens_remaining=77)
    raw = json.dumps(payload)
    assert "482910" not in raw and "123456" not in raw
    assert payload["otp_token"] == "[REDACTED]"
    assert payload["whatsapp_verify_token"] == "[REDACTED]"
    assert payload["tokens_remaining"] == "[REDACTED]"  # fuera de la allowlist


def test_otp_token_embedded_in_message_text_is_redacted() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "login otp_token=482910", (), None)
    assert "482910" not in JsonFormatter().format(record)


@pytest.mark.parametrize(
    "key",
    [
        "input_tokens",
        "output_tokens",
        "tokens_in",
        "tokens_out",
        "total_tokens",
        "max_tokens",
        "cached_tokens",
    ],  # fmt: skip
)
def test_llm_metrics_allowlist_is_preserved(key: str) -> None:
    assert not is_sensitive_key(key, 42)
    assert render(**{key: 42})[key] == 42
    assert is_sensitive_key(key, "secreto-string")  # un string con esa clave sigue redactado
