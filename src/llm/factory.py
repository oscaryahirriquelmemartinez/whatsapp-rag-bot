"""Fábrica de proveedores y del `LLMGateway` a partir de `Settings` (variables de entorno).

- `LLM_PROVIDER` / `LLM_MODEL`: primario. `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL`: respaldo.
- openai_compatible lee `LLM_BASE_URL`/`LLM_API_KEY` (primario) o
  `LLM_FALLBACK_BASE_URL`/`LLM_FALLBACK_API_KEY` (respaldo).
- Cada cliente creado se registra en el `AsyncExitStack` para cerrarse al apagar (sin fugas).
- `apply_llm_profile`: aplica `LLM_TIER` (paid / google_free / ollama) una vez, al arrancar.
- `build_judge_gateway`: juez con `JUDGE_*` (o heredando del agente con `JUDGE_PROVIDER=inherit`).
"""

from contextlib import AsyncExitStack
from typing import Any, Literal, Protocol

from pydantic import SecretStr

from src.agents.llm import LLMGateway
from src.config import (
    GEMINI_AGENT_MODEL,
    GEMINI_JUDGE_MODEL,
    GEMINI_OPENAI_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OLLAMA_OPENAI_BASE_URL,
    OLLAMA_PLACEHOLDER_API_KEY,
    Settings,
)
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.base import LLMProvider
from src.llm.mock import MockProvider
from src.llm.openai_compat import OpenAICompatibleProvider

Role = Literal["primary", "fallback"]


class ClosableProvider(LLMProvider, Protocol):
    async def aclose(self) -> None: ...


def apply_llm_profile(settings: Settings) -> Settings:
    """Devuelve una copia de `settings` con el perfil `LLM_TIER` resuelto y aplicado.

    Los valores fijados explícitamente por el usuario (`LLM_MODEL`, `JUDGE_MODEL`,
    `LLM_FALLBACK_PROVIDER`, `LLM_API_KEY`) se respetan. `paid`/`explicit` no cambian nada.
    Las reglas de producción ya se validaron al construir `Settings` (fail-fast).
    """
    tier = settings.resolve_llm_tier()
    explicit = settings.model_fields_set
    update: dict[str, Any] = {}
    if tier == "google_free":
        update = {
            "llm_provider": "openai_compatible",
            "llm_base_url": GEMINI_OPENAI_BASE_URL,
            "llm_api_key": settings.gemini_api_key,
        }
        if "llm_model" not in explicit:
            update["llm_model"] = GEMINI_AGENT_MODEL
        if "judge_model" not in explicit:
            update["judge_model"] = GEMINI_JUDGE_MODEL
    elif tier == "ollama":
        model = settings.llm_model if "llm_model" in explicit else OLLAMA_DEFAULT_MODEL
        update = {
            "llm_provider": "openai_compatible",
            "llm_base_url": OLLAMA_OPENAI_BASE_URL,
            "llm_model": model,
        }
        if "llm_api_key" not in explicit:
            update["llm_api_key"] = SecretStr(OLLAMA_PLACEHOLDER_API_KEY)
        if model not in settings.llm_extra_prices_per_mtok:  # local: costo cero registrado
            update["llm_extra_prices_per_mtok"] = {
                **settings.llm_extra_prices_per_mtok,
                model: (0.0, 0.0),
            }
    else:
        return settings
    if "llm_fallback_provider" not in explicit:  # sin fallback salvo configuración explícita
        update["llm_fallback_provider"] = "none"
    update["llm_tier"] = tier
    return settings.model_copy(update=update)


_JUDGE_SETTING_NAMES = {
    "llm_base_url": "judge_base_url",
    "llm_api_key": "judge_api_key",
    "anthropic_api_key": "judge_api_key",
}


def judge_settings(settings: Settings) -> Settings:
    """Vista de `settings` para el juez: con `JUDGE_PROVIDER != inherit` usa `JUDGE_*`."""
    if settings.judge_provider == "inherit":
        return settings
    update: dict[str, Any] = {
        "llm_provider": settings.judge_provider,
        "llm_model": settings.judge_model,
        "llm_base_url": settings.judge_base_url,
        "llm_api_key": settings.judge_api_key,
        "llm_fallback_provider": "none",
    }
    if settings.judge_provider == "anthropic" and settings.judge_api_key.get_secret_value().strip():
        update["anthropic_api_key"] = settings.judge_api_key  # si no, reutiliza ANTHROPIC_API_KEY
    return settings.model_copy(update=update)


def missing_judge_settings(settings: Settings) -> list[str]:
    if settings.judge_provider == "inherit":
        return settings.missing_llm_settings(role="primary")
    missing = judge_settings(settings).missing_llm_settings(role="primary")
    return list(dict.fromkeys(_JUDGE_SETTING_NAMES.get(name, name) for name in missing))


def build_judge_gateway(settings: Settings, stack: AsyncExitStack) -> LLMGateway:
    """Gateway del juez: sin fallback, `JUDGE_MODEL` y techo `JUDGE_MAX_TOKENS`."""
    return build_gateway(
        judge_settings(settings),
        stack,
        model=settings.judge_model,
        max_tokens=settings.judge_max_tokens,
        use_fallback=False,
    )


def build_provider(kind: str, role: Role, settings: Settings) -> ClosableProvider:
    if kind == "anthropic":
        return AnthropicProvider(settings.anthropic_api_key.get_secret_value())
    if kind == "openai_compatible":
        if role == "primary":
            url, key = settings.llm_base_url, settings.llm_api_key
        else:
            url, key = settings.llm_fallback_base_url, settings.llm_fallback_api_key
        return OpenAICompatibleProvider(url, key.get_secret_value())
    if kind == "mock":
        if settings.app_env == "production":
            raise ValueError("El proveedor 'mock' está prohibido en producción")
        return MockProvider()
    raise ValueError(f"proveedor LLM desconocido: {kind}")


def build_gateway(
    settings: Settings,
    stack: AsyncExitStack,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    use_fallback: bool = True,
    only: Role | None = None,
) -> LLMGateway:
    """Construye el gateway. `only` fija un único proveedor (comparación primario vs respaldo
    en evals) y desactiva el fallback."""
    # Fail-fast al arranque: todo modelo usado necesita precio (base o LLM_EXTRA_PRICES_PER_MTOK).
    role_scope: Role | None = (
        only if only is not None else ("primary" if not use_fallback else None)
    )
    unpriced = settings.llm_models_without_price(*([model] if model else []), role=role_scope)
    if unpriced:
        raise ValueError(
            "faltan precios en llm_prices_per_mtok / LLM_EXTRA_PRICES_PER_MTOK para: "
            + ", ".join(unpriced)
        )
    built: dict[tuple[str, Role], ClosableProvider] = {}

    def provider(kind: str, role: Role) -> ClosableProvider:
        # Mismo proveedor sin URL propia (anthropic/mock) -> se reutiliza la instancia.
        key: tuple[str, Role] = (kind, role if kind == "openai_compatible" else "primary")
        if key not in built:
            built[key] = build_provider(kind, role, settings)
            stack.push_async_callback(built[key].aclose)
        return built[key]

    fallback_kind = settings.llm_fallback_provider
    if only == "fallback":
        if fallback_kind == "none" or not settings.llm_fallback_model:
            raise ValueError("no hay proveedor de respaldo configurado")
        primary = provider(fallback_kind, "fallback")
        primary_model = model or settings.llm_fallback_model
    else:
        primary = provider(settings.llm_provider, "primary")
        primary_model = model or settings.llm_model

    fallback_model: str | None = None
    fallback = None
    if use_fallback and only is None and fallback_kind != "none" and settings.llm_fallback_model:
        fallback_model = settings.llm_fallback_model
        fallback = provider(fallback_kind, "fallback")

    return LLMGateway(
        primary,
        model=primary_model,
        fallback_model=fallback_model,
        fallback_backend=fallback,
        prices_per_mtok=settings.effective_llm_prices,
        max_tokens=max_tokens or settings.llm_max_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
        effort=settings.llm_effort,
        max_attempts=settings.llm_max_attempts,
        fallback_max_attempts=settings.llm_fallback_max_attempts,
        total_timeout_seconds=settings.llm_total_timeout_seconds,
        primary_budget_fraction=settings.llm_primary_budget_fraction if fallback else None,
    )
