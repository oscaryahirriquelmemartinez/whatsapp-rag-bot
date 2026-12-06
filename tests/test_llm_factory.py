"""Paso 3 · Selección de proveedor por entorno y validaciones de configuración."""

from contextlib import AsyncExitStack
from typing import Any

import pytest

from src.config import Settings
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.factory import build_gateway
from src.llm.mock import MockProvider
from src.llm.openai_compat import OpenAICompatibleProvider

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
PRICES = {
    "claude-3-5-haiku-20241022": (4.0, 20.0),
    "claude-3-7-sonnet-20250219": (2.0, 10.0),
    "gpt-x": (1.0, 2.0),
}


def settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[call-arg]


async def test_default_is_anthropic_primary_and_fallback_sharing_one_client() -> None:
    async with AsyncExitStack() as stack:
        gw = build_gateway(settings(anthropic_api_key="k"), stack)
        assert isinstance(gw._backend, AnthropicProvider)  # noqa: SLF001
        assert gw._fallback_backend is gw._backend  # noqa: SLF001
        assert gw._primary_fraction == 0.6  # noqa: SLF001


async def test_cross_provider_fallback_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "gpt-x")
    monkeypatch.setenv("LLM_FALLBACK_BASE_URL", "https://llm.test/v1")
    monkeypatch.setenv("LLM_FALLBACK_API_KEY", "fb-secret")
    monkeypatch.setenv(
        "LLM_PRICES_PER_MTOK", '{"claude-3-5-haiku-20241022": [4, 20], "gpt-x": [1, 2]}'
    )
    s = settings(anthropic_api_key="k")
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack)
        assert isinstance(gw._backend, AnthropicProvider)  # noqa: SLF001
        fallback = gw._fallback_backend  # noqa: SLF001
        assert isinstance(fallback, OpenAICompatibleProvider) and gw._fallback == "gpt-x"  # noqa: SLF001
        assert "fb-secret" not in repr(fallback)
    assert fallback._client.is_closed  # noqa: SLF001  el stack lo cerró


async def test_only_selects_a_single_provider_without_fallback() -> None:
    s = settings(
        llm_provider="mock",
        llm_model="claude-3-5-haiku-20241022",
        llm_fallback_provider="openai_compatible",
        llm_fallback_model="gpt-x",
        llm_fallback_base_url="https://llm.test/v1",
        llm_fallback_api_key="k",
        llm_prices_per_mtok=PRICES,
    )
    async with AsyncExitStack() as stack:
        primary = build_gateway(s, stack, only="primary")
        assert isinstance(primary._backend, MockProvider) and primary._fallback is None  # noqa: SLF001
        fallback = build_gateway(s, stack, only="fallback")
        assert isinstance(fallback._backend, OpenAICompatibleProvider)  # noqa: SLF001
        assert fallback._model == "gpt-x" and fallback._fallback is None  # noqa: SLF001


async def test_fallback_none_disables_the_second_leg() -> None:
    async with AsyncExitStack() as stack:
        gw = build_gateway(settings(llm_provider="mock", llm_fallback_provider="none"), stack)
        assert gw._fallback is None and gw._primary_fraction is None  # noqa: SLF001
        with pytest.raises(ValueError, match="respaldo"):
            build_gateway(
                settings(llm_provider="mock", llm_fallback_provider="none"), stack, only="fallback"
            )


def test_production_forbids_mock() -> None:
    with pytest.raises(ValueError, match="mock"):
        settings(**PROD, anthropic_api_key="k", llm_provider="mock")
    with pytest.raises(ValueError, match="mock"):
        settings(**PROD, anthropic_api_key="k", llm_fallback_provider="mock")


def test_production_requires_credentials_of_the_chosen_providers() -> None:
    with pytest.raises(ValueError, match="anthropic_api_key"):
        settings(**PROD)
    with pytest.raises(ValueError, match="llm_fallback_base_url.*llm_fallback_api_key"):
        settings(**PROD, anthropic_api_key="k", llm_fallback_provider="openai_compatible")
    with pytest.raises(ValueError, match="llm_base_url"):
        settings(**PROD, llm_provider="openai_compatible", llm_fallback_provider="none")
    ok = settings(
        **PROD,
        llm_provider="openai_compatible",
        llm_base_url="https://llm.test/v1",
        llm_api_key="k",
        llm_fallback_provider="none",
    )
    assert ok.missing_llm_settings() == []  # no exige ANTHROPIC_API_KEY si no se usa


def test_production_requires_https_for_openai_compatible() -> None:
    with pytest.raises(ValueError, match="https"):
        settings(
            **PROD,
            anthropic_api_key="k",
            llm_fallback_provider="openai_compatible",
            llm_fallback_base_url="http://llm.test/v1",
            llm_fallback_api_key="k",
        )


def test_local_allows_http_for_self_hosted_models() -> None:
    s = settings(
        llm_fallback_provider="openai_compatible",
        llm_fallback_base_url="http://localhost:11434/v1",
    )
    assert "llm_fallback_api_key" in s.missing_llm_settings()  # avisa, pero no bloquea en local


def test_missing_price_for_the_fallback_model_fails_fast() -> None:
    s = settings(
        llm_provider="mock",
        llm_fallback_provider="mock",
        llm_fallback_model="modelo-sin-precio",
    )

    async def build() -> None:
        async with AsyncExitStack() as stack:
            build_gateway(s, stack)

    import asyncio

    with pytest.raises(ValueError, match="precios"):
        asyncio.run(build())


# ===== Precios de modelos externos (LLM_EXTRA_PRICES_PER_MTOK) ================================

OPENAI_FALLBACK: dict[str, Any] = {
    "anthropic_api_key": "k",
    "llm_fallback_provider": "openai_compatible",
    "llm_fallback_base_url": "https://llm.test/v1",
    "llm_fallback_api_key": "k",
}


async def test_extra_prices_from_env_enable_an_external_fallback_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("LLM_EXTRA_PRICES_PER_MTOK", '{"gpt-4.1-mini": [0.4, 1.6]}')
    s = settings(**OPENAI_FALLBACK)
    assert s.llm_extra_prices_per_mtok == {"gpt-4.1-mini": (0.4, 1.6)}
    assert s.effective_llm_prices["claude-3-5-haiku-20241022"] == (0.8, 4.0)  # la base se conserva
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack)
        assert gw._fallback == "gpt-4.1-mini"  # noqa: SLF001
        assert gw.cost_usd("gpt-4.1-mini", 1_000_000, 1_000_000) == pytest.approx(2.0)


async def test_local_model_can_cost_zero() -> None:
    s = settings(
        llm_provider="openai_compatible",
        llm_model="llama3.1:8b",
        llm_base_url="http://localhost:11434/v1",
        llm_fallback_provider="none",
        llm_extra_prices_per_mtok={"llama3.1:8b": [0.0, 0.0]},
    )
    async with AsyncExitStack() as stack:
        gw = build_gateway(s, stack)
        assert gw.cost_usd("llama3.1:8b", 10_000, 10_000) == 0.0


def test_extra_prices_override_the_base_table() -> None:
    s = settings(llm_extra_prices_per_mtok={"claude-3-5-haiku-20241022": [1.0, 2.0]})
    assert s.effective_llm_prices["claude-3-5-haiku-20241022"] == (1.0, 2.0)


@pytest.mark.parametrize(
    "raw",
    [
        '{"gpt-x": [-0.1, 1.0]}',  # precio negativo
        '{"gpt-x": [1.0, -2]}',
        '{"gpt-x": [1.0]}',  # falta el precio de salida
        '{"gpt-x": [1.0, 2.0, 3.0]}',
        '{"gpt-x": ["gratis", 1.0]}',
        '{"": [1.0, 1.0]}',  # nombre de modelo vacío
        '{"gpt-x": [1e999, 1.0]}',  # infinito
        "no-es-json",
        "[1, 2]",
    ],
)
def test_invalid_extra_prices_are_rejected(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    from pydantic import ValidationError
    from pydantic_settings import SettingsError

    monkeypatch.setenv("LLM_EXTRA_PRICES_PER_MTOK", raw)
    with pytest.raises((ValidationError, SettingsError)):
        settings()


async def test_missing_price_lists_every_unpriced_model() -> None:
    s = settings(
        **{**OPENAI_FALLBACK, "llm_fallback_model": "gpt-sin-precio"},
        llm_extra_prices_per_mtok={"otro-modelo": [1.0, 1.0]},
    )
    assert s.llm_models_without_price("judge-sin-precio") == ["judge-sin-precio", "gpt-sin-precio"]
    async with AsyncExitStack() as stack:
        with pytest.raises(ValueError, match="LLM_EXTRA_PRICES_PER_MTOK.*gpt-sin-precio"):
            build_gateway(s, stack)
        with pytest.raises(ValueError, match="judge-sin-precio"):
            build_gateway(s, stack, model="judge-sin-precio", use_fallback=False)


def test_fallback_none_does_not_require_a_fallback_price() -> None:
    s = settings(llm_fallback_provider="none", llm_fallback_model="sin-precio")
    assert s.llm_models_without_price() == []
