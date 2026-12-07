"""LLM_TIER (paid / google_free / ollama), response_format JSON y juez desacoplado (JUDGE_*)."""

import json
from contextlib import AsyncExitStack
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from src.config import (
    GEMINI_OPENAI_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OLLAMA_OPENAI_BASE_URL,
    Settings,
)
from src.evals import __main__ as cli
from src.evals.judge import LLMJudge
from src.evals.suite import run_suite
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.errors import ProviderSchemaError
from src.llm.factory import apply_llm_profile, build_gateway, missing_judge_settings
from src.llm.mock import MockProvider
from src.llm.openai_compat import OpenAICompatibleProvider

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
    assert (s.llm_model, s.judge_model) == ("gemini-2.5-flash", "gemini-2.5-pro")
    assert s.llm_fallback_provider == "none" and s.missing_llm_settings() == []
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack)
        assert isinstance(gw._backend, OpenAICompatibleProvider)  # noqa: SLF001
        assert gw._fallback is None and GEMINI_KEY not in repr(gw._backend)  # noqa: SLF001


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
    assert applied.llm_provider == "anthropic" and applied.llm_fallback_provider == "anthropic"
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
