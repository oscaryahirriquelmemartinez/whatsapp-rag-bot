"""LLM_TIER (paid / google_free / ollama), response_format JSON y juez desacoplado (JUDGE_*)."""

import json
import logging
import ssl
import sys
from contextlib import AsyncExitStack
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from src.agents.llm import LLMGateway, LLMTarget
from src.config import (
    GEMINI_OPENAI_BASE_URL,
    GROQ_OPENAI_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OLLAMA_OPENAI_BASE_URL,
    Settings,
)
from src.evals import __main__ as cli
from src.evals.judge import LLMJudge
from src.evals.suite import run_suite
from src.llm import openai_compat
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.errors import (
    LLMTransportError,
    LLMUnavailableError,
    ProviderRateLimitError,
    ProviderSchemaError,
    http_error,
)
from src.llm.factory import (
    apply_llm_profile,
    build_fallback_chain,
    build_gateway,
    missing_judge_settings,
)
from src.llm.mock import MockProvider
from src.llm.openai_compat import OpenAICompatibleProvider, build_ssl_verify

GEMINI_KEY = "gemini-SECRETO-nunca-en-logs-123"
PROD: dict[str, Any] = {
    "app_env": "production",
    "database_url": "postgresql://x",
    "redis_url": "redis://x",
    "crm_base_url": "https://crm.test",
    "crm_api_token": "t",
    "internal_alert_webhook_url": "https://alerts.test",
    "internal_alert_secret": "s",
    "whatsapp_app_secret": "s",
    "whatsapp_verify_token": "v",
    "embedding_api_key": "e",
}
_ENV_VARS = (
    "APP_ENV",
    "LLM_TIER",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_FALLBACK_PROVIDER",
    "LLM_FALLBACK_API_KEY",
    "JUDGE_MODEL",
    "JUDGE_PROVIDER",
    "JUDGE_BASE_URL",
    "JUDGE_API_KEY",
    "JUDGE_MAX_TOKENS",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "ANTHROPIC_MODEL",
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "OLLAMA_BASE_URL",
    "LLM_USE_SYSTEM_TRUSTSTORE",
    "ALLOW_FREE_TIER_IN_PRODUCTION",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:  # el entorno del desarrollador no debe alterar la resolución
        monkeypatch.delenv(name, raising=False)


def settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, **kwargs)


# ===== 1. Resolución de LLM_TIER ==============================================================


async def test_local_with_gemini_key_resolves_google_free(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    raw = settings(app_env="local")
    assert raw.resolve_llm_tier() == "google_free"
    s = apply_llm_profile(raw)
    assert s.llm_tier == "google_free" and s.llm_provider == "openai_compatible"
    assert s.llm_base_url == GEMINI_OPENAI_BASE_URL
    assert s.llm_api_key.get_secret_value() == GEMINI_KEY
    assert s.llm_model == "gemini-3-flash-preview"
    # gemini-3.5-flash ya no es el juez por defecto: sin GROQ_API_KEY se exige JUDGE_* explícito.
    assert s.judge_model != "gemini-3.5-flash" and s.judge_provider == "inherit"
    assert missing_judge_settings(s) == ["judge_model"]
    # Cadena Día 0 en local: Google -> Ollama (sin Groq por falta de GROQ_API_KEY).
    assert s.llm_fallback_provider == "openai_compatible"
    assert s.llm_fallback_base_url == OLLAMA_OPENAI_BASE_URL
    assert s.missing_llm_settings() == []
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack)
        assert isinstance(gw._backend, OpenAICompatibleProvider)  # noqa: SLF001
        assert gw.chain == [("google", "gemini-3-flash-preview"), ("ollama", "qwen2.5:7b")]
        assert GEMINI_KEY not in repr(gw._backend)  # noqa: SLF001


def test_google_free_keeps_an_explicitly_configured_fallback_and_model() -> None:
    s = apply_llm_profile(
        settings(
            app_env="development",
            gemini_api_key=GEMINI_KEY,
            llm_model="gemini-2.5-pro",
            judge_model="gemini-2.5-flash",
            llm_fallback_provider="mock",
        )
    )
    assert s.llm_tier == "google_free" and s.llm_fallback_provider == "mock"
    assert (s.llm_model, s.judge_model) == ("gemini-2.5-pro", "gemini-2.5-flash")


async def test_local_without_cloud_keys_resolves_ollama_at_zero_cost() -> None:
    raw = settings(app_env="local")
    assert raw.resolve_llm_tier() == "ollama"
    s = apply_llm_profile(raw)
    assert s.llm_tier == "ollama" and s.llm_provider == "openai_compatible"
    assert (s.llm_base_url, s.llm_model) == (OLLAMA_OPENAI_BASE_URL, OLLAMA_DEFAULT_MODEL)
    assert s.effective_llm_prices[OLLAMA_DEFAULT_MODEL] == (0.0, 0.0)
    assert s.llm_fallback_provider == "none" and s.missing_llm_settings() == []
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack)
        assert gw.cost_usd(OLLAMA_DEFAULT_MODEL, 10_000, 10_000) == 0.0
    custom = apply_llm_profile(settings(app_env="development", llm_model="llama3.1:8b"))
    assert custom.llm_model == "llama3.1:8b"
    assert custom.effective_llm_prices["llama3.1:8b"] == (0.0, 0.0)


def test_paid_credentials_win_and_leave_the_configuration_untouched() -> None:
    anthropic = settings(app_env="local", anthropic_api_key="k", gemini_api_key=GEMINI_KEY)
    assert anthropic.resolve_llm_tier() == "paid"
    applied = apply_llm_profile(anthropic)
    # Paid primero; el respaldo es el siguiente eslabón de la cadena (Google AI Studio).
    assert applied.llm_provider == "anthropic" and applied.llm_model == "claude-3-5-haiku-latest"
    assert applied.llm_fallback_provider == "openai_compatible"
    assert applied.llm_fallback_base_url == GEMINI_OPENAI_BASE_URL
    compat = settings(
        llm_provider="openai_compatible", llm_base_url="https://llm.test/v1", llm_api_key="k"
    )
    assert compat.resolve_llm_tier() == "paid"


def test_auto_respects_an_explicit_provider_and_non_local_environments() -> None:
    mock = settings(app_env="local", llm_provider="mock")
    assert mock.resolve_llm_tier() == "explicit"
    assert apply_llm_profile(mock) is mock
    assert settings(app_env="staging").resolve_llm_tier() == "explicit"  # ollama solo local/dev
    staging = settings(app_env="staging", gemini_api_key=GEMINI_KEY)
    assert staging.resolve_llm_tier() == "google_free"


def test_explicit_tiers_and_env_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_TIER", "ollama")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert settings(app_env="staging").resolve_llm_tier() == "ollama"  # LLM_TIER explícito gana
    monkeypatch.setenv("LLM_TIER", "google_free")
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        settings()
    monkeypatch.setenv("LLM_TIER", "paid")
    assert apply_llm_profile(settings()).llm_provider == "anthropic"


# ===== 1b. Producción: fail-fast ==============================================================


@pytest.mark.parametrize("tier", ["google_free", "ollama"])
def test_production_forbids_free_and_local_tiers(tier: str) -> None:
    with pytest.raises(ValidationError, match="prohibido en producción"):
        settings(**PROD, anthropic_api_key="k", gemini_api_key=GEMINI_KEY, llm_tier=tier)


def test_production_forbids_mock_for_agent_and_judge() -> None:
    with pytest.raises(ValidationError, match="mock"):
        settings(**PROD, anthropic_api_key="k", llm_provider="mock")
    with pytest.raises(ValidationError, match="mock"):
        settings(**PROD, anthropic_api_key="k", judge_provider="mock")


def test_production_auto_never_falls_back_to_free_or_local_tiers() -> None:
    with pytest.raises(ValidationError, match="anthropic_api_key"):  # solo GEMINI: no basta
        settings(**PROD, gemini_api_key=GEMINI_KEY)
    s = settings(**PROD, anthropic_api_key="k", gemini_api_key=GEMINI_KEY)
    assert s.resolve_llm_tier() == "paid" and apply_llm_profile(s).llm_provider == "anthropic"


# ===== 2. response_format JSON en OpenAICompatibleProvider ====================================


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


def _compat(content: str) -> tuple[OpenAICompatibleProvider, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2},
        }
        return httpx.Response(200, json=body)

    base = "https://llm.test/v1"
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=base)
    return OpenAICompatibleProvider(base, "k", client=client), seen


async def test_structured_output_sends_json_object_response_format() -> None:
    p, seen = _compat('{"answer": "sí"}')
    result = await p.generate_structured(
        model="m", system="sys", user="u", schema=Answer, max_tokens=64, timeout_seconds=1.0
    )
    assert result.value == Answer(answer="sí") and result.input_tokens == 7
    body = json.loads(seen[0].content)
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 64
    system = body["messages"][0]["content"]
    assert system.startswith("sys") and "JSON Schema" in system and '"answer"' in system


async def test_plain_completion_does_not_send_response_format() -> None:
    p, seen = _compat("hola")
    await p.complete(
        model="m", system="s", user="u", max_tokens=64, timeout_seconds=1.0, effort="low"
    )
    assert "response_format" not in json.loads(seen[0].content)


async def test_json_mode_keeps_strict_pydantic_validation_and_schema_error_contract() -> None:
    p, _ = _compat('{"answer": "x", "hack": 1}')
    with pytest.raises(ProviderSchemaError) as exc:
        await p.generate_structured(
            model="m", system="s", user="u", schema=Answer, max_tokens=64, timeout_seconds=1.0
        )
    assert exc.value.input_tokens == 7 and exc.value.output_tokens == 2


# ===== 3. Juez desacoplado (JUDGE_*) y JUDGE_MAX_TOKENS =======================================


def test_judge_max_tokens_default_and_bounds() -> None:
    assert settings().judge_max_tokens == 1536 and settings().judge_provider == "inherit"
    for bad in (255, 8193):
        with pytest.raises(ValidationError):
            settings(judge_max_tokens=bad)


async def test_inherited_judge_uses_judge_max_tokens_instead_of_512() -> None:
    s = settings(anthropic_api_key="k", judge_max_tokens=3000)
    async with AsyncExitStack() as stack:
        judge, name = cli._build_judge("llm", s, stack)
    assert isinstance(judge, LLMJudge) and name == "llm:claude-3-7-sonnet-20250219"
    gateway = judge._gateway
    assert isinstance(gateway._backend, AnthropicProvider)  # type: ignore[attr-defined]  # noqa: SLF001
    assert gateway._max_tokens == 3000  # type: ignore[attr-defined]  # noqa: SLF001


async def test_decoupled_judge_builds_its_own_gateway_from_judge_settings() -> None:
    s = settings(
        llm_provider="mock",
        llm_model="claude-3-5-haiku-20241022",
        judge_provider="openai_compatible",
        judge_base_url="https://judge.test/v1",
        judge_api_key="judge-secret",
        judge_model="gpt-4.1",
    )
    async with AsyncExitStack() as stack:
        judge, name = cli._build_judge("llm", s, stack)
        assert isinstance(judge, LLMJudge) and name == "llm:gpt-4.1"
        gateway = judge._gateway
        backend = gateway._backend  # type: ignore[attr-defined]  # noqa: SLF001
        assert isinstance(backend, OpenAICompatibleProvider)
        assert "judge-secret" not in repr(backend)
        assert gateway._model == "gpt-4.1" and gateway._fallback is None  # type: ignore[attr-defined]  # noqa: SLF001
        assert gateway._max_tokens == 1536  # type: ignore[attr-defined]  # noqa: SLF001
    assert backend._client.is_closed  # noqa: SLF001  el stack cerró el cliente del juez
    assert s.llm_provider == "mock"  # el agente no cambia


async def test_decoupled_judge_validates_credentials_model_and_price() -> None:
    base: dict[str, Any] = {"llm_provider": "mock", "judge_provider": "openai_compatible"}
    assert missing_judge_settings(settings(**base)) == ["judge_base_url", "judge_api_key"]
    async with AsyncExitStack() as stack:
        with pytest.raises(SystemExit, match="JUDGE_BASE_URL, JUDGE_API_KEY"):
            cli._build_judge("llm", settings(**base), stack)
        ready = {**base, "judge_base_url": "https://j.test/v1", "judge_api_key": "k"}
        same = settings(**ready, judge_model="claude-3-5-haiku-20241022")
        with pytest.raises(SystemExit, match="distinto"):
            cli._build_judge("llm", same, stack)
        with pytest.raises(SystemExit, match="precio"):
            cli._build_judge("llm", settings(**ready, judge_model="juez-sin-precio"), stack)
        anthropic_judge = settings(llm_provider="mock", judge_provider="anthropic")
        with pytest.raises(SystemExit, match="JUDGE_API_KEY"):
            cli._build_judge("llm", anthropic_judge, stack)
        judge, _ = cli._build_judge(
            "llm", settings(llm_provider="mock", judge_provider="mock"), stack
        )
        assert isinstance(judge._gateway._backend, MockProvider)  # type: ignore[attr-defined]  # noqa: SLF001


def test_production_requires_https_for_the_decoupled_judge() -> None:
    with pytest.raises(ValidationError, match="judge_base_url"):
        settings(
            **PROD,
            anthropic_api_key="k",
            judge_provider="openai_compatible",
            judge_base_url="http://judge.test/v1",
        )


# ===== 3b. --case-delay-seconds ===============================================================


def test_case_delay_flag_defaults_to_zero_and_rejects_negatives(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli.build_parser()
    assert parser.parse_args([]).case_delay_seconds == 0.0
    assert parser.parse_args(["--case-delay-seconds", "4.5"]).case_delay_seconds == 4.5
    for bad in ("-1", "nan", "abc"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--case-delay-seconds", bad])
    assert "case-delay-seconds" in capsys.readouterr().err


async def test_run_suite_rejects_a_negative_case_delay() -> None:
    with pytest.raises(ValueError, match="case_delay_seconds"):
        await run_suite(None, None, judge=None, case_delay_seconds=-0.1)  # type: ignore[arg-type]


# ===== 4. Cadena ordenada Día 0 (LLM_TIER=auto) ===============================================

OPENAI_KEY = "sk-openai-SECRETO-123"
GROQ_KEY = "gsk-groq-SECRETO-456"
ALL_KEYS: dict[str, Any] = {
    "openai_api_key": OPENAI_KEY,
    "anthropic_api_key": "sk-ant-SECRETO",
    "gemini_api_key": GEMINI_KEY,
    "groq_api_key": GROQ_KEY,
}
FULL_CHAIN = [
    ("openai", "gpt-4.1-mini"),
    ("anthropic", "claude-3-5-haiku-latest"),
    ("groq", "openai/gpt-oss-120b"),
    ("google", "gemini-3-flash-preview"),
    ("ollama", "qwen2.5:7b"),
]


async def test_full_chain_openai_anthropic_groq_google_ollama_in_order() -> None:
    s = apply_llm_profile(settings(app_env="local", **ALL_KEYS))
    assert s.llm_tier == "paid" and s.llm_provider == "openai_compatible"
    assert (s.llm_base_url, s.llm_model) == ("https://api.openai.com/v1", "gpt-4.1-mini")
    assert s.llm_fallback_provider == "anthropic"
    assert s.llm_fallback_model == "claude-3-5-haiku-latest"
    links = build_fallback_chain(s)
    assert [(link.provider, link.model) for link in links] == FULL_CHAIN
    assert [link.base_url for link in links][2:] == [
        GROQ_OPENAI_BASE_URL,
        GEMINI_OPENAI_BASE_URL,
        OLLAMA_OPENAI_BASE_URL,
    ]
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack)
        assert gw.chain == FULL_CHAIN
        for secret in (OPENAI_KEY, GROQ_KEY, GEMINI_KEY):
            assert secret not in repr(links) and secret not in repr(gw.chain)
    # Precios por defecto: Paid con costo, Free Cloud / Local en cero.
    prices = s.effective_llm_prices
    assert prices["gpt-4.1-mini"] == (0.4, 1.6) and prices["claude-3-5-haiku-latest"] == (0.8, 4.0)
    for free in ("gemini-3-flash-preview", "gemini-3.5-flash", "gemini-3.5-flash-lite"):
        assert prices[free] == (0.0, 0.0)
    assert prices["openai/gpt-oss-120b"] == prices["qwen2.5:7b"] == (0.0, 0.0)


def test_qwen_judge_price_is_registered_by_default() -> None:
    s = settings()
    assert s.llm_extra_prices_per_mtok == {}  # sin LLM_EXTRA_PRICES_PER_MTOK
    assert s.llm_prices_per_mtok["qwen/qwen3.8-27b"] == (0.0, 0.0)
    assert s.effective_llm_prices["qwen/qwen3.8-27b"] == (0.0, 0.0)


def test_without_paid_keys_the_chain_starts_at_groq_then_google() -> None:
    raw = settings(app_env="development", gemini_api_key=GEMINI_KEY, groq_api_key=GROQ_KEY)
    assert raw.resolve_llm_tier() == "groq_free"
    s = apply_llm_profile(raw)
    assert [link.provider for link in build_fallback_chain(s)] == ["groq", "google", "ollama"]
    assert (s.llm_base_url, s.llm_model) == (GROQ_OPENAI_BASE_URL, "openai/gpt-oss-120b")
    assert (s.llm_fallback_base_url, s.llm_fallback_model) == (
        GEMINI_OPENAI_BASE_URL,
        "gemini-3-flash-preview",
    )
    # Juez por defecto: qwen/qwen3.8-27b en Groq (familia distinta al evaluado gpt-oss).
    assert (s.judge_provider, s.judge_model) == ("inherit", "qwen/qwen3.8-27b")
    assert s.judge_model != s.llm_model and missing_judge_settings(s) == []
    assert s.judge_model in s.effective_llm_prices
    groq_only = apply_llm_profile(settings(app_env="staging", groq_api_key=GROQ_KEY))
    assert groq_only.llm_tier == "groq_free"
    assert [link.provider for link in build_fallback_chain(groq_only)] == ["groq"]


def test_google_primary_judge_is_gpt_oss_on_groq_or_requires_explicit_judge() -> None:
    s = apply_llm_profile(
        settings(
            app_env="development",
            llm_tier="google_free",
            gemini_api_key=GEMINI_KEY,
            groq_api_key=GROQ_KEY,
        )
    )
    assert s.llm_model == "gemini-3-flash-preview"
    assert (s.judge_provider, s.judge_model, s.judge_base_url) == (
        "openai_compatible",
        "openai/gpt-oss-120b",
        GROQ_OPENAI_BASE_URL,
    )
    assert s.judge_api_key.get_secret_value() == GROQ_KEY and missing_judge_settings(s) == []
    # Sin GROQ_API_KEY: JUDGE_* explícito obligatorio; uno explícito se respeta.
    bare = apply_llm_profile(settings(app_env="development", gemini_api_key=GEMINI_KEY))
    assert missing_judge_settings(bare) == ["judge_model"]
    with pytest.raises(SystemExit, match="JUDGE_MODEL"):
        cli._build_judge("llm", bare, AsyncExitStack())
    custom = apply_llm_profile(
        settings(app_env="development", gemini_api_key=GEMINI_KEY, judge_model="gemini-2.5-pro")
    )
    assert custom.judge_model == "gemini-2.5-pro" and missing_judge_settings(custom) == []


@pytest.mark.parametrize("env", ["staging", "production"])
def test_ollama_is_never_in_the_chain_in_staging_or_production(env: str) -> None:
    extra = PROD if env == "production" else {"app_env": env}
    s = settings(**extra, **ALL_KEYS, ollama_base_url="http://127.0.0.1:11434/v1")
    providers = [link.provider for link in build_fallback_chain(apply_llm_profile(s))]
    assert "ollama" not in providers
    expected = ["openai", "anthropic"]
    if env == "staging":
        expected += ["groq", "google"]
    assert providers == expected
    # local/development: incluido automáticamente; OLLAMA_BASE_URL explícito cambia la URL.
    dev = settings(app_env="development", ollama_base_url="http://gpu-box:11434/v1")
    links = build_fallback_chain(dev)
    assert [(link.provider, link.base_url) for link in links] == [
        ("ollama", "http://gpu-box:11434/v1")
    ]
    assert build_fallback_chain(settings(app_env="local"))[0].base_url == OLLAMA_OPENAI_BASE_URL


def test_allow_free_tier_in_production_rule() -> None:
    free = {"gemini_api_key": GEMINI_KEY, "groq_api_key": GROQ_KEY}
    with pytest.raises(ValidationError, match="Paid"):  # por defecto: exige Paid
        settings(**PROD, **free)
    with_paid = settings(**PROD, **free, openai_api_key=OPENAI_KEY)
    assert [link.provider for link in build_fallback_chain(with_paid)] == ["openai"]

    mvp = settings(**PROD, **free, allow_free_tier_in_production=True)
    assert [link.provider for link in build_fallback_chain(mvp)] == ["groq", "google"]
    applied = apply_llm_profile(mvp)
    assert applied.llm_tier == "groq_free" and applied.missing_llm_settings() == []
    assert settings(**PROD, **free, allow_free_tier_in_production=True, llm_tier="google_free")
    # mock, Ollama y loopback siguen bloqueados aunque se permita la capa gratuita.
    with pytest.raises(ValidationError, match="mock"):
        settings(**PROD, **free, allow_free_tier_in_production=True, llm_provider="mock")
    with pytest.raises(ValidationError, match="prohibido en producción"):
        settings(**PROD, **free, allow_free_tier_in_production=True, llm_tier="ollama")
    with pytest.raises(ValidationError, match="loopback"):
        settings(
            **PROD,
            allow_free_tier_in_production=True,
            llm_provider="openai_compatible",
            llm_base_url="https://127.0.0.1:11434/v1",
            llm_api_key="k",
            llm_fallback_provider="none",
        )
    with pytest.raises(ValidationError, match="Paid|openai_api_key"):  # sin ninguna clave
        settings(**PROD, allow_free_tier_in_production=True)


# ===== 5. Gateway multi-proveedor: cooldown y presupuesto compartido ==========================

PRICES: dict[str, tuple[float, float]] = {"ma": (1.0, 1.0), "mb": (1.0, 1.0), "mc": (1.0, 1.0)}


async def _no_sleep(_: float) -> None:
    return None


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _chain_gateway(*providers: MockProvider, **kwargs: Any) -> LLMGateway:
    models = ("ma", "mb", "mc")
    targets = [LLMTarget(p, models[i], provider=p.provider_name) for i, p in enumerate(providers)]
    base: dict[str, Any] = {
        "prices_per_mtok": PRICES,
        "max_tokens": 64,
        "timeout_seconds": 5.0,
        "sleep": _no_sleep,
        "min_fallback_budget_seconds": 1.5,
    }
    return LLMGateway(chain=targets, **{**base, **kwargs})


async def test_429_puts_the_provider_in_cooldown_and_next_requests_skip_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    clock = _Clock()
    a = MockProvider(
        completions=[ProviderRateLimitError(retry_after_seconds=30.0), "a-ok"], provider_name="a"
    )
    b = MockProvider(completions=["b-1", "b-2"], provider_name="b")
    gw = _chain_gateway(a, b, clock=clock)

    text, usage = await gw.complete("s", "u")
    assert (text, usage.provider, usage.fallback_hops) == ("b-1", "b", 1) and usage.fallback_used
    assert len(a.calls) == 1  # Retry-After 30 s > presupuesto: sin dormir, salta al siguiente

    text, usage = await gw.complete("s", "u")  # `a` en cooldown: directo al eslabón sano
    assert (text, usage.fallback_hops) == ("b-2", 0) and len(a.calls) == 1
    assert usage.fallback_used  # no respondió el primer eslabón configurado

    clock.now += 31  # expira el Retry-After: `a` vuelve a la cadena
    text, usage = await gw.complete("s", "u")
    assert (text, usage.provider, usage.fallback_used) == ("a-ok", "a", False)

    cooldown = [r for r in caplog.records if r.message == "llm_provider_cooldown"]
    assert cooldown and cooldown[0].cooldown_s == 30.0 and cooldown[0].reason == "rate_limited"
    done = [r for r in caplog.records if r.message == "llm_completed"]
    assert [(r.provider_used, r.model_used, r.fallback_hops) for r in done] == [
        ("b", "mb", 1),
        ("b", "mb", 0),
        ("a", "ma", 0),
    ]


async def test_429_without_retry_after_uses_default_cooldown_and_consecutive_failures() -> None:
    clock = _Clock()
    a = MockProvider(completions=[http_error(429)], provider_name="a")
    b = MockProvider(completions=[http_error(503)] * 2 + ["b-ok", "b-ok2"], provider_name="b")
    c = MockProvider(completions=["c-1", "c-2"], provider_name="c")
    gw = _chain_gateway(
        a, b, c, clock=clock, max_attempts=1, failure_threshold=1, rng=lambda: 0.0
    )
    text, usage = await gw.complete("s", "u")  # a: 429 -> cooldown 60 s; b: 503 -> umbral 1
    assert (text, usage.provider, usage.fallback_hops) == ("c-1", "c", 2)
    clock.now += 59
    text, _ = await gw.complete("s", "u")
    assert text == "c-2" and len(a.calls) == 1 and len(b.calls) == 1
    clock.now += 2  # ambos expiran: `a` ya no tiene respuestas -> "{}" por defecto
    text, usage = await gw.complete("s", "u")
    assert usage.provider == "a" and len(a.calls) == 2


async def test_all_providers_in_cooldown_are_still_probed_in_order() -> None:
    clock = _Clock()
    a = MockProvider(completions=[http_error(429), "a-ok"], provider_name="a")
    gw = _chain_gateway(a, clock=clock, max_attempts=1)
    with pytest.raises(LLMUnavailableError):
        await gw.complete("s", "u")  # 429 -> cooldown de 60 s del único eslabón
    text, _ = await gw.complete("s", "u")  # único eslabón en cooldown: se sondea igual
    assert text == "a-ok"


async def test_shared_budget_aborts_instead_of_jumping_with_less_than_min_fallback() -> None:
    a = MockProvider(completions=[http_error(503)], provider_name="a")
    b = MockProvider(completions=["b-ok"], provider_name="b")
    gw = _chain_gateway(a, b, max_attempts=1)
    with pytest.raises(LLMUnavailableError):
        await gw.complete("s", "u", budget_seconds=1.0)  # quedan < 1.5 s para saltar
    assert len(a.calls) == 1 and b.calls == []  # no se salta a `b`: se respeta el SLA

    a2 = MockProvider(completions=[http_error(503)], provider_name="a")
    b2 = MockProvider(completions=["b-ok"], provider_name="b")
    text, usage = await _chain_gateway(a2, b2, max_attempts=1).complete(
        "s", "u", budget_seconds=5.0
    )
    assert text == "b-ok" and usage.fallback_hops == 1


def test_chain_and_legacy_signatures_are_mutually_exclusive() -> None:
    a = MockProvider(provider_name="a")
    with pytest.raises(ValueError, match="chain"):
        LLMGateway(
            a,
            model="ma",
            chain=[LLMTarget(a, "ma")],
            prices_per_mtok=PRICES,
            max_tokens=64,
            timeout_seconds=1.0,
        )
    with pytest.raises(ValueError, match="vacía"):
        LLMGateway(chain=[], prices_per_mtok=PRICES, max_tokens=64, timeout_seconds=1.0)
    with pytest.raises(ValueError, match="precios"):
        LLMGateway(
            chain=[LLMTarget(a, "sin-precio")],
            prices_per_mtok=PRICES,
            max_tokens=64,
            timeout_seconds=1.0,
        )


# ===== 6. TLS (truststore), diagnóstico de transporte y tokens de salida ======================


def test_truststore_is_used_by_default_and_falls_back_to_verify_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import truststore

    ctx = build_ssl_verify(True)
    assert isinstance(ctx, truststore.SSLContext) and isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert build_ssl_verify(False) is True  # nunca False
    monkeypatch.setitem(sys.modules, "truststore", None)  # ImportError al importar
    assert build_ssl_verify(True) is True


async def test_factory_propagates_llm_use_system_truststore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[bool] = []

    def spy(flag: bool) -> bool:
        seen.append(flag)
        return True

    monkeypatch.setattr(openai_compat, "build_ssl_verify", spy)
    for flag in (True, False):
        s = apply_llm_profile(
            settings(app_env="staging", groq_api_key=GROQ_KEY, llm_use_system_truststore=flag)
        )
        async with AsyncExitStack() as stack:
            build_gateway(s, stack)
    assert seen == [True, False]


async def test_transport_error_reports_the_sanitized_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"refused {request.headers['authorization']}", request=request)

    secret = "sk-SECRETO-transporte"
    base = "https://llm.test/v1"
    client = httpx.AsyncClient(transport=httpx.MockTransport(down), base_url=base)
    p = OpenAICompatibleProvider(base, secret, client=client, provider_name="groq")
    with pytest.raises(LLMTransportError, match="cause=ConnectError") as exc:
        await p.complete(
            model="m", system="s", user="u", max_tokens=8, timeout_seconds=1.0, effort="low"
        )
    assert secret not in str(exc.value) and "Bearer" not in str(exc.value)
    logged = [r for r in caplog.records if r.message == "llm_transport_error"]
    assert logged and logged[0].error_type == "ConnectError" and logged[0].provider == "groq"
    assert all(secret not in r.getMessage() and secret not in str(r.__dict__) for r in logged)


@pytest.mark.parametrize(
    ("usage", "expected_out"),
    [
        ({"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 15}, 8),
        ({"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 15}, 3),
        ({"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7}, 0),
        ({"prompt_tokens": 7, "completion_tokens": 0}, 0),
    ],
)
async def test_output_tokens_fall_back_to_total_minus_prompt(
    usage: dict[str, int], expected_out: int
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"content": "hola"}, "finish_reason": "stop"}]}
        return httpx.Response(200, json={**body, "usage": usage})

    base = "https://llm.test/v1"
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=base)
    raw = await OpenAICompatibleProvider(base, "k", client=client).complete(
        model="m", system="s", user="u", max_tokens=8, timeout_seconds=1.0, effort="low"
    )
    assert (raw.input_tokens, raw.output_tokens) == (7, expected_out)
