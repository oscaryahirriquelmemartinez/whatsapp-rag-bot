"""Fábrica de proveedores y del `LLMGateway` a partir de `Settings` (variables de entorno).

- `LLM_PROVIDER` / `LLM_MODEL`: primario. `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL`: respaldo.
- openai_compatible lee `LLM_BASE_URL`/`LLM_API_KEY` (primario) o
  `LLM_FALLBACK_BASE_URL`/`LLM_FALLBACK_API_KEY` (respaldo).
- Cada cliente creado se registra en el `AsyncExitStack` para cerrarse al apagar (sin fugas).
- `apply_llm_profile`: aplica `LLM_TIER` (paid / google_free / ollama) una vez, al arrancar.
- `build_fallback_chain`: cadena ordenada Día 0 de `LLM_TIER=auto`
  (OpenAI -> Anthropic -> Groq -> Google AI Studio -> Ollama), solo con credenciales presentes.
- `build_judge_gateway`: juez con `JUDGE_*` (o heredando del agente con `JUDGE_PROVIDER=inherit`).
- Juez gratuito por defecto (familia distinta al evaluado): primario Groq (`openai/gpt-oss-120b`)
  -> `qwen/qwen3.8-27b` en Groq; primario Google -> `openai/gpt-oss-120b` en Groq si hay
  `GROQ_API_KEY`, si no se exige `JUDGE_*` explícito.
"""

from contextlib import AsyncExitStack
from typing import Any, Literal, Protocol

from pydantic import SecretStr

from src.agents.llm import LLMGateway, LLMTarget
from src.config import (
    GEMINI_AGENT_MODEL,
    GEMINI_OPENAI_BASE_URL,
    GROQ_DEFAULT_MODEL,
    GROQ_JUDGE_MODEL,
    GROQ_OPENAI_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OLLAMA_OPENAI_BASE_URL,
    OLLAMA_PLACEHOLDER_API_KEY,
    LLMChainLink,
    Settings,
    is_loopback_url,
)
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.base import LLMProvider
from src.llm.mock import MockProvider
from src.llm.openai_compat import OpenAICompatibleProvider

Role = Literal["primary", "fallback"]


class ClosableProvider(LLMProvider, Protocol):
    async def aclose(self) -> None: ...


def build_fallback_chain(settings: Settings) -> list[LLMChainLink]:
    """Cadena ordenada de `LLM_TIER=auto` (ver `Settings.llm_chain_links`), con fail-fast:

    - producción sin ALLOW_FREE_TIER_IN_PRODUCTION: exige al menos un proveedor Paid (los Free
      Cloud ya quedan excluidos);
    - producción/staging: nunca Ollama ni URLs loopback (`127.0.0.1`/`localhost`).
    """
    links = settings.llm_chain_links()
    if settings.app_env == "production":
        if not settings.allow_free_tier_in_production and not any(
            link.tier == "paid" for link in links
        ):
            raise ValueError(
                "producción requiere un proveedor Paid (OPENAI_API_KEY o ANTHROPIC_API_KEY) "
                "o ALLOW_FREE_TIER_IN_PRODUCTION=true"
            )
    if settings.app_env in ("staging", "production"):
        links = [
            link
            for link in links
            if link.tier != "local" and not (link.base_url and is_loopback_url(link.base_url))
        ]
    if not links:
        raise ValueError(
            "LLM_TIER=auto sin proveedores: configura OPENAI_API_KEY, ANTHROPIC_API_KEY, "
            "GEMINI_API_KEY o GROQ_API_KEY (Ollama solo en local/development)"
        )
    return links


def _chain_role_update(link: LLMChainLink, role: Role) -> dict[str, Any]:
    if role == "primary":
        update: dict[str, Any] = {"llm_provider": link.kind, "llm_model": link.model}
        if link.kind == "openai_compatible":
            update |= {"llm_base_url": link.base_url, "llm_api_key": link.api_key}
        return update
    update = {"llm_fallback_provider": link.kind, "llm_fallback_model": link.model}
    if link.kind == "openai_compatible":
        update |= {"llm_fallback_base_url": link.base_url, "llm_fallback_api_key": link.api_key}
    return update


_JUDGE_FIELDS = frozenset({"judge_model", "judge_provider", "judge_base_url", "judge_api_key"})


def _free_judge_update(settings: Settings, head: str) -> dict[str, Any]:
    """Juez gratuito por defecto según el primario Free Cloud (nunca `gemini-3.5-flash`).

    - Groq (`openai/gpt-oss-120b`): `qwen/qwen3.8-27b` heredando el endpoint Groq del agente.
    - Google: `openai/gpt-oss-120b` en Groq (juez desacoplado) si hay `GROQ_API_KEY`; si no,
      no se fija nada y `missing_judge_settings` exige `JUDGE_*` explícito.
    Cualquier `JUDGE_*` explícito se respeta.
    """
    if _JUDGE_FIELDS & settings.model_fields_set:
        return {}
    if head == "groq":
        return {"judge_model": GROQ_JUDGE_MODEL}
    if head == "google" and settings.groq_api_key.get_secret_value().strip():
        return {
            "judge_provider": "openai_compatible",
            "judge_model": GROQ_DEFAULT_MODEL,
            "judge_base_url": GROQ_OPENAI_BASE_URL,
            "judge_api_key": settings.groq_api_key,
        }
    return {}


def _apply_auto_chain(settings: Settings) -> Settings:
    """`LLM_TIER=auto` sin configuración manual: primario/respaldo = 2 primeros eslabones (para
    `missing_llm_settings`, evals `--only` y el juez) y el gateway usa la cadena completa."""
    links = settings.llm_chain_links()
    if not links:
        return settings
    head = links[0]
    update = _chain_role_update(head, "primary")
    if len(links) > 1:
        update |= _chain_role_update(links[1], "fallback")
    else:
        update["llm_fallback_provider"] = "none"
    update |= _free_judge_update(settings, head.provider)
    prices = settings.effective_llm_prices
    local_unpriced = {link.model: (0.0, 0.0) for link in links if link.tier == "local"}
    local_unpriced = {m: p for m, p in local_unpriced.items() if m not in prices}
    if local_unpriced:  # local: costo cero registrado
        update["llm_extra_prices_per_mtok"] = {
            **settings.llm_extra_prices_per_mtok,
            **local_unpriced,
        }
    update["llm_tier"] = head.resolved_tier
    applied = settings.model_copy(update=update)
    applied._auto_chain = True  # noqa: SLF001
    return applied


def apply_llm_profile(settings: Settings) -> Settings:
    """Devuelve una copia de `settings` con el perfil `LLM_TIER` resuelto y aplicado.

    Con `LLM_TIER=auto` sin `LLM_PROVIDER`/`LLM_FALLBACK_PROVIDER` manuales se aplica la cadena
    ordenada Día 0 (`build_fallback_chain`). En otro caso, los valores fijados explícitamente
    (`LLM_MODEL`, `JUDGE_MODEL`, `LLM_FALLBACK_PROVIDER`, `LLM_API_KEY`) se respetan y
    `paid`/`explicit` no cambian nada. Las reglas de producción ya se validaron al construir
    `Settings` (fail-fast).
    """
    if settings.uses_auto_chain():
        return _apply_auto_chain(settings)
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
        update |= _free_judge_update(settings, "google")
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


def _needs_explicit_judge(settings: Settings) -> bool:
    """Primario Google sin juez gratuito por defecto (sin GROQ_API_KEY): exige `JUDGE_*`."""
    return (
        settings.llm_tier == "google_free"
        and settings.judge_provider == "inherit"
        and not (_JUDGE_FIELDS & settings.model_fields_set)
    )


def missing_judge_settings(settings: Settings) -> list[str]:
    if _needs_explicit_judge(settings):
        return ["judge_model"]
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
        return OpenAICompatibleProvider(
            url,
            key.get_secret_value(),
            use_system_truststore=settings.llm_use_system_truststore,
        )
    if kind == "mock":
        if settings.app_env == "production":
            raise ValueError("El proveedor 'mock' está prohibido en producción")
        return MockProvider()
    raise ValueError(f"proveedor LLM desconocido: {kind}")


def build_chain_provider(link: LLMChainLink, settings: Settings) -> ClosableProvider:
    if link.kind == "anthropic":
        return AnthropicProvider(link.api_key.get_secret_value())
    return OpenAICompatibleProvider(
        link.base_url,
        link.api_key.get_secret_value(),
        provider_name=link.provider,
        use_system_truststore=settings.llm_use_system_truststore,
    )


def _resilience_kwargs(settings: Settings) -> dict[str, Any]:
    return {
        "prices_per_mtok": settings.effective_llm_prices,
        "timeout_seconds": settings.llm_timeout_seconds,
        "effort": settings.llm_effort,
        "max_attempts": settings.llm_max_attempts,
        "fallback_max_attempts": settings.llm_fallback_max_attempts,
        "total_timeout_seconds": settings.llm_total_timeout_seconds,
        "min_fallback_budget_seconds": settings.llm_min_fallback_budget_seconds,
        "cooldown_seconds": settings.llm_provider_cooldown_seconds,
        "failure_threshold": settings.llm_circuit_failure_threshold,
    }


def build_chain_gateway(
    settings: Settings, stack: AsyncExitStack, *, max_tokens: int | None = None
) -> LLMGateway:
    """Gateway con la cadena ordenada completa (un cliente por eslabón, cerrado por `stack`)."""
    links = build_fallback_chain(settings)
    prices = settings.effective_llm_prices
    unpriced = [m for m in dict.fromkeys(link.model for link in links) if m not in prices]
    if unpriced:
        raise ValueError(
            "faltan precios en llm_prices_per_mtok / LLM_EXTRA_PRICES_PER_MTOK para: "
            + ", ".join(unpriced)
        )
    targets: list[LLMTarget] = []
    for link in links:
        backend = build_chain_provider(link, settings)
        stack.push_async_callback(backend.aclose)
        targets.append(LLMTarget(backend, link.model, provider=link.provider))
    return LLMGateway(
        chain=targets,
        max_tokens=max_tokens or settings.llm_max_tokens,
        primary_budget_fraction=settings.llm_primary_budget_fraction if len(targets) > 1 else None,
        **_resilience_kwargs(settings),
    )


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
    en evals) y desactiva el fallback. Con la cadena auto aplicada (`apply_llm_profile`) y
    fallback activo, usa la cadena ordenada completa."""
    if settings.auto_chain_applied and use_fallback and only is None and model is None:
        return build_chain_gateway(settings, stack, max_tokens=max_tokens)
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
        max_tokens=max_tokens or settings.llm_max_tokens,
        primary_budget_fraction=settings.llm_primary_budget_fraction if fallback else None,
        **_resilience_kwargs(settings),
    )
