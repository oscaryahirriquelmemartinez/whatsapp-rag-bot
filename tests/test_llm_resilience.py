"""Paso 3 · LLMGateway: BilledError/ProviderSchemaError, fallback entre proveedores y deadline."""

import asyncio
import json
import logging
import time

import pytest

from src.agents.llm import LLMGateway, LLMUnavailableError, RawCompletion
from src.llm.errors import (
    LLMEmptyError,
    LLMRefusalError,
    ProviderRateLimitError,
    ProviderSchemaError,
    ProviderTimeoutError,
    http_error,
)
from src.llm.mock import MockProvider
from src.observability.logging import JsonFormatter
from tests.test_llm import PRICES, FakeBackend

OK = RawCompletion("hola", 1_000, 500)


async def _no_sleep(_: float) -> None:
    return None


def gateway(backend: object, **kwargs: object) -> LLMGateway:
    base: dict[str, object] = {
        "model": "main",
        "fallback_model": "fb",
        "prices_per_mtok": PRICES,
        "max_tokens": 256,
        "timeout_seconds": 5.0,
        "sleep": _no_sleep,
    }
    return LLMGateway(backend, **{**base, **kwargs})  # type: ignore[arg-type]


# ===== 1. BilledError: sin reintento en el mismo modelo, se cobra y pasa al respaldo ==========


@pytest.mark.parametrize(
    "error",
    [
        ProviderSchemaError("p", 300, 100),
        LLMRefusalError("r", 300, 100),
        LLMEmptyError("e", 300, 100),
    ],
    ids=["schema", "refusal", "empty"],
)
async def test_billed_errors_go_to_fallback_and_are_charged(error: Exception) -> None:
    backend = FakeBackend({"main": [error, OK], "fb": [OK]})
    text, usage = await gateway(backend).complete("s", "u")
    assert [c[0] for c in backend.calls] == ["main", "fb"]  # NO reintentó "main"
    assert text == "hola" and usage.fallback_used
    wasted = (300 * 4.0 + 100 * 20.0) / 1_000_000  # precio de "main"
    fallback = (1_000 * 2.0 + 500 * 10.0) / 1_000_000
    assert usage.cost_usd == pytest.approx(wasted + fallback)


async def test_schema_error_on_both_legs_reports_wasted_cost() -> None:
    backend = FakeBackend(
        {"main": [ProviderSchemaError("p", 100, 0)], "fb": [ProviderSchemaError("p", 100, 0)]}
    )
    with pytest.raises(LLMUnavailableError) as exc:
        await gateway(backend).complete("s", "u")
    assert exc.value.wasted_cost_usd == pytest.approx((100 * 4.0 + 100 * 2.0) / 1_000_000)
    assert len(backend.calls) == 2


async def test_schema_error_never_escapes_the_gateway_raw() -> None:
    backend = FakeBackend({"main": [ProviderSchemaError("p")], "fb": []})
    with pytest.raises(LLMUnavailableError):
        await gateway(backend, fallback_model=None).complete("s", "u")


# ===== 2. Fallback entre proveedores distintos ===============================================


async def test_cross_provider_fallback_uses_the_second_backend() -> None:
    primary = MockProvider(completions=[http_error(503)] * 3, provider_name="anthropic")
    secondary = MockProvider(completions=["respaldo"], provider_name="openai_compatible")
    gw = gateway(primary, fallback_backend=secondary)
    text, usage = await gw.complete("s", "u")
    assert text == "respaldo" and usage.fallback_used
    assert usage.provider == "openai_compatible" and usage.model == "fb"
    assert len(primary.calls) == 3 and len(secondary.calls) == 1  # 3 intentos máx. en 5xx
    assert usage.latency_ms is not None and usage.ttft_ms is None


async def test_primary_success_reports_provider_metadata() -> None:
    primary = MockProvider(completions=["ok"], provider_name="anthropic")
    _, usage = await gateway(primary).complete("s", "u")
    assert (usage.provider, usage.model, usage.fallback_used) == ("anthropic", "main", False)
    assert usage.estimated_cost_usd == usage.cost_usd


@pytest.mark.parametrize("status", [400, 401, 403, 422])
async def test_client_errors_are_not_retried_across_providers(status: int) -> None:
    primary = MockProvider(completions=[http_error(status)], provider_name="a")
    secondary = MockProvider(completions=["ok"], provider_name="b")
    _, usage = await gateway(primary, fallback_backend=secondary).complete("s", "u")
    assert len(primary.calls) == 1 and usage.provider == "b"


def test_fallback_backend_requires_fallback_model() -> None:
    with pytest.raises(ValueError, match="fallback_model"):
        gateway(MockProvider(), fallback_model=None, fallback_backend=MockProvider())
    with pytest.raises(ValueError):
        gateway(MockProvider(), primary_budget_fraction=0)
    with pytest.raises(ValueError):
        gateway(MockProvider(), max_tokens=0)


# ===== 3. Deadline compartido ===============================================================


class _Hanging:
    name = "hanging"

    def __init__(self) -> None:
        self.timeouts: list[float] = []

    async def complete(self, **kwargs: object) -> RawCompletion:
        self.timeouts.append(float(kwargs["timeout_seconds"]))  # type: ignore[arg-type]
        await asyncio.sleep(30)
        raise AssertionError


async def test_primary_budget_fraction_leaves_time_for_the_fallback() -> None:
    primary = _Hanging()
    secondary = MockProvider(completions=["respaldo"], provider_name="b")
    gw = gateway(
        primary,
        fallback_backend=secondary,
        total_timeout_seconds=1.0,
        primary_budget_fraction=0.5,
    )
    started = time.perf_counter()
    text, usage = await gw.complete("s", "u")
    assert text == "respaldo" and usage.fallback_used
    assert 0.4 < time.perf_counter() - started < 0.9


async def test_without_fraction_a_hanging_primary_exhausts_the_deadline() -> None:
    gw = gateway(
        _Hanging(), fallback_backend=MockProvider(provider_name="b"), total_timeout_seconds=0.3
    )
    with pytest.raises(LLMUnavailableError, match="deadline"):
        await gw.complete("s", "u")


async def test_each_attempt_timeout_is_clipped_to_the_remaining_deadline() -> None:
    primary = _Hanging()
    gw = gateway(primary, fallback_model=None, timeout_seconds=7.0, total_timeout_seconds=0.5)
    with pytest.raises(LLMUnavailableError):
        await gw.complete("s", "u")
    assert primary.timeouts and primary.timeouts[0] <= 0.5


async def test_turn_budget_shorter_than_attempt_timeout_is_respected() -> None:
    primary = _Hanging()
    gw = gateway(primary, fallback_model=None, timeout_seconds=7.0, total_timeout_seconds=20)
    with pytest.raises(LLMUnavailableError):
        await gw.complete("s", "u", budget_seconds=0.2)
    assert primary.timeouts[0] <= 0.2


class _SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class _Slow:
    """Responde tras `delay` segundos (uso real de tiempo, sin colgarse)."""

    name = "slow"

    def __init__(self, delay: float) -> None:
        self.delay = delay

    async def complete(self, **_: object) -> RawCompletion:
        await asyncio.sleep(self.delay)
        return RawCompletion("tarde pero bien", 10, 5)


async def test_retry_after_beyond_primary_budget_skips_sleep_and_goes_to_fallback() -> None:
    sleeps = _SleepRecorder()
    primary = MockProvider(
        completions=[ProviderRateLimitError(retry_after_seconds=30.0)], provider_name="a"
    )
    secondary = MockProvider(completions=["respaldo"], provider_name="b")
    gw = gateway(
        primary,
        fallback_backend=secondary,
        total_timeout_seconds=10.0,
        primary_budget_fraction=0.6,  # tramo primario: 6 s < Retry-After 30 s
        sleep=sleeps,
    )
    started = time.perf_counter()
    text, usage = await gw.complete("s", "u")
    assert text == "respaldo" and usage.provider == "b" and usage.fallback_used
    assert sleeps.delays == []  # NO durmió
    assert len(primary.calls) == 1  # no reintentó el primario
    assert time.perf_counter() - started < 0.5


async def test_exponential_backoff_beyond_primary_budget_also_skips_sleep() -> None:
    sleeps = _SleepRecorder()
    primary = MockProvider(completions=[http_error(503)], provider_name="a")
    secondary = MockProvider(completions=["respaldo"], provider_name="b")
    gw = gateway(
        primary,
        fallback_backend=secondary,
        total_timeout_seconds=0.6,
        primary_budget_fraction=0.5,  # tramo primario 0.3 s < backoff 0.5 s (rng=1)
        sleep=sleeps,
        rng=lambda: 1.0,
    )
    text, _ = await gw.complete("s", "u")
    assert text == "respaldo" and sleeps.delays == [] and len(primary.calls) == 1


async def test_retry_after_within_budget_is_honored_as_minimum_delay() -> None:
    sleeps = _SleepRecorder()
    primary = MockProvider(
        completions=[ProviderRateLimitError(retry_after_seconds=1.5), "ok"], provider_name="a"
    )
    gw = gateway(primary, total_timeout_seconds=20.0, sleep=sleeps, rng=lambda: 0.0)
    text, usage = await gw.complete("s", "u")
    assert text == "ok" and not usage.fallback_used
    assert sleeps.delays == [1.5]  # el backoff (0 por rng) sube al Retry-After


async def test_without_fallback_retry_after_beyond_deadline_fails_fast() -> None:
    sleeps = _SleepRecorder()
    primary = MockProvider(
        completions=[ProviderRateLimitError(retry_after_seconds=60.0)], provider_name="a"
    )
    gw = gateway(primary, fallback_model=None, total_timeout_seconds=5.0, sleep=sleeps)
    started = time.perf_counter()
    with pytest.raises(LLMUnavailableError):
        await gw.complete("s", "u")
    assert sleeps.delays == [] and time.perf_counter() - started < 0.5


async def test_without_fallback_the_primary_gets_100_percent_of_the_deadline() -> None:
    # Con fracción 0.5 y respaldo, 0.7 s excedería el tramo del primario (0.5 s). Sin respaldo
    # la fracción NO se aplica: el primario dispone del deadline completo (1.0 s).
    gw = gateway(
        _Slow(0.7), fallback_model=None, total_timeout_seconds=1.0, primary_budget_fraction=0.5
    )
    text, usage = await gw.complete("s", "u")
    assert text == "tarde pero bien" and not usage.fallback_used


async def test_with_fallback_the_same_slow_primary_is_cut_at_its_share() -> None:
    secondary = MockProvider(completions=["respaldo"], provider_name="b")
    gw = gateway(
        _Slow(0.7),
        fallback_backend=secondary,
        total_timeout_seconds=1.0,
        primary_budget_fraction=0.5,
    )
    text, usage = await gw.complete("s", "u")
    assert text == "respaldo" and usage.fallback_used


async def test_timeouts_are_retried_within_the_deadline() -> None:
    primary = MockProvider(completions=[ProviderTimeoutError("a"), "ok"], provider_name="a")
    text, usage = await gateway(primary).complete("s", "u")
    assert text == "ok" and len(primary.calls) == 2 and not usage.fallback_used


# ===== 4. Observabilidad sin payloads ========================================================


async def test_llm_call_logs_metadata_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    secret_prompt = "mi tarjeta 4111 1111 1111 1111 y ana@example.com"
    primary = MockProvider(completions=[http_error(429), "respuesta privada"], provider_name="a")
    await gateway(primary).complete("system secreto", secret_prompt)
    calls = [r for r in caplog.records if r.message == "llm_call"]
    assert [getattr(r, "outcome", None) for r in calls] == ["ProviderRateLimitError", "ok"]
    for record in calls:
        payload = json.loads(JsonFormatter().format(record))
        assert {"provider", "llm_model", "attempt", "outcome", "latency_ms"} <= set(payload)
    dumped = json.dumps([JsonFormatter().format(r) for r in caplog.records])
    for leaked in ("4111", "ana@example.com", "system secreto", "respuesta privada"):
        assert leaked not in dumped
