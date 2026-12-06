"""Fábrica de proveedores y del `LLMGateway` a partir de `Settings` (variables de entorno).

- `LLM_PROVIDER` / `LLM_MODEL`: primario. `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL`: respaldo.
- openai_compatible lee `LLM_BASE_URL`/`LLM_API_KEY` (primario) o
  `LLM_FALLBACK_BASE_URL`/`LLM_FALLBACK_API_KEY` (respaldo).
- Cada cliente creado se registra en el `AsyncExitStack` para cerrarse al apagar (sin fugas).
"""

from contextlib import AsyncExitStack
from typing import Literal, Protocol

from src.agents.llm import LLMGateway
from src.config import Settings
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.base import LLMProvider
from src.llm.mock import MockProvider
from src.llm.openai_compat import OpenAICompatibleProvider

Role = Literal["primary", "fallback"]


class ClosableProvider(LLMProvider, Protocol):
    async def aclose(self) -> None: ...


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
