"""Configuración de la aplicación leída exclusivamente desde variables de entorno."""

import ipaddress
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import Field, PrivateAttr, SecretStr, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderKind = Literal["anthropic", "openai_compatible", "mock"]
LLMRole = Literal["primary", "fallback"]
# LLM_TIER: perfil de arranque. "auto" decide por credenciales y APP_ENV (ver `resolve_llm_tier`).
LLMTier = Literal["auto", "paid", "google_free", "ollama"]
# "explicit": auto respeta la configuración manual (LLM_PROVIDER explícito o sin perfil aplicable).
ResolvedLLMTier = Literal["paid", "google_free", "groq_free", "ollama", "explicit"]
FORBIDDEN_TIERS_IN_PRODUCTION: frozenset[str] = frozenset({"google_free", "ollama"})
FREE_TIERS: frozenset[str] = frozenset({"google_free"})

# Paid: OpenAI y Anthropic.
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4.1-mini"
ANTHROPIC_DEFAULT_MODEL = "claude-3-5-haiku-latest"
# Perfil google_free: endpoint OpenAI-compatible de Gemini (capa gratuita; en producción solo con
# ALLOW_FREE_TIER_IN_PRODUCTION=true).
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_AGENT_MODEL = "gemini-3-flash-preview"
# Free Cloud: Groq (OpenAI-compatible).
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
# Juez gratuito por defecto con primario Groq: familia distinta (Qwen) al evaluado (gpt-oss).
GROQ_JUDGE_MODEL = "qwen/qwen3.8-27b"
# Embeddings: OpenAI (estándar) o Google AI (endpoint OpenAI-compatible) con 1536 dimensiones,
# alineadas con `vector(1536)` de db/schema.sql.
OPENAI_EMBEDDING_MODEL = "text-embedding-3-large"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"  # sobrescribible con GEMINI_EMBEDDING_MODEL
EMBEDDING_SCHEMA_DIMS = 1536
EmbeddingProvider = Literal["custom", "openai", "google", "none"]
# Perfil ollama: servidor local OpenAI-compatible (solo local/development en modo auto).
OLLAMA_OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
OLLAMA_DEFAULT_MODEL = "qwen2.5:7b"
# Ollama ignora la autenticación; marcador documentado por Ollama (no es un secreto).
OLLAMA_PLACEHOLDER_API_KEY = "ollama"
# USD por millón de tokens: finito y >= 0 (0.0 permitido para modelos locales).
Price = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]

ChainProvider = Literal["openai", "anthropic", "google", "groq", "ollama"]
ChainTier = Literal["paid", "free_cloud", "local"]
_CHAIN_TIER_LABEL: dict[ChainProvider, ResolvedLLMTier] = {
    "openai": "paid",
    "anthropic": "paid",
    "google": "google_free",
    "groq": "groq_free",
    "ollama": "ollama",
}


@dataclass(frozen=True)
class LLMChainLink:
    """Eslabón de la cadena ordenada Día 0 (`LLM_TIER=auto`). Sin secretos en `repr`."""

    provider: ChainProvider
    kind: Literal["anthropic", "openai_compatible"]
    tier: ChainTier
    model: str
    base_url: str = ""
    api_key: SecretStr = SecretStr("")

    @property
    def resolved_tier(self) -> ResolvedLLMTier:
        return _CHAIN_TIER_LABEL[self.provider]


@dataclass(frozen=True)
class EmbeddingConfig:
    """Proveedor de embeddings resuelto (`Settings.resolve_embedding_config`). Sin secretos en
    `repr`."""

    provider: EmbeddingProvider
    base_url: str
    model: str
    dims: int
    api_key: SecretStr = SecretStr("")


def is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _has(secret: SecretStr) -> bool:
    return bool(secret.get_secret_value().strip())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        env_ignore_empty=True,
    )

    app_env: Literal["local", "development", "staging", "production"] = "local"
    database_url: str = ""
    redis_url: str = ""
    crm_base_url: str = ""
    crm_api_token: SecretStr = SecretStr("")
    internal_alert_webhook_url: str = ""
    internal_alert_secret: SecretStr = SecretStr("")

    whatsapp_app_secret: SecretStr = SecretStr("")
    whatsapp_verify_token: SecretStr = SecretStr("")
    whatsapp_access_token: SecretStr = SecretStr("")
    whatsapp_api_base_url: str = "https://graph.facebook.com/v21.0"
    # phone_number_id de WhatsApp -> tenant_id (JSON en el entorno).
    tenant_by_phone_number_id: dict[str, str] = Field(default_factory=dict)

    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_model: str = ANTHROPIC_DEFAULT_MODEL
    # --- Cadena Día 0 (LLM_TIER=auto): Paid -> Free Cloud -> Local -----------------------------
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = OPENAI_DEFAULT_BASE_URL
    openai_model: str = OPENAI_DEFAULT_MODEL
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = GROQ_DEFAULT_MODEL
    ollama_base_url: str = ""  # vacío = http://127.0.0.1:11434/v1 (solo local/development)
    # TLS con el almacén de certificados del sistema (truststore); nunca verify=False.
    llm_use_system_truststore: bool = True
    # MVP inicial: permite Google AI Studio / Groq en producción (mock y loopback siguen vetados).
    allow_free_tier_in_production: bool = False
    # Resiliencia de la cadena: presupuesto mínimo para saltar de eslabón y cooldown por proveedor.
    llm_min_fallback_budget_seconds: float = Field(default=1.5, ge=0, le=30)
    llm_provider_cooldown_seconds: float = Field(default=60.0, ge=0, le=3600)
    llm_circuit_failure_threshold: int = Field(default=3, ge=1, le=20)
    # --- Perfil LLM al arrancar (LLM_TIER) -----------------------------------------------------
    # "ollama" está prohibido en producción; "google_free" solo con ALLOW_FREE_TIER_IN_PRODUCTION.
    llm_tier: LLMTier = "auto"
    gemini_api_key: SecretStr = SecretStr("")
    # --- Paso 3: proveedor agnóstico -----------------------------------------------------------
    # LLM_PROVIDER / LLM_FALLBACK_PROVIDER. "mock" está prohibido en producción.
    llm_provider: LLMProviderKind = "anthropic"
    llm_fallback_provider: LLMProviderKind | Literal["none"] = "anthropic"
    # Solo para proveedores openai_compatible (primario / respaldo respectivamente).
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_fallback_base_url: str = ""
    llm_fallback_api_key: SecretStr = SecretStr("")
    # Fracción máxima del deadline del LLM que puede consumir el primario (resto: respaldo).
    llm_primary_budget_fraction: float = Field(default=0.6, gt=0, le=1)
    llm_model: str = "claude-3-5-haiku-20241022"
    llm_fallback_model: str = "claude-3-7-sonnet-20250219"
    llm_effort: Literal["low", "medium", "high"] = "low"
    # USD por millón de tokens (entrada, salida) por modelo.
    llm_prices_per_mtok: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "claude-3-5-haiku-20241022": (0.8, 4.0),
            "claude-3-7-sonnet-20250219": (3.0, 15.0),
            "gpt-4.1-mini": (0.4, 1.6),
            "gpt-4.1": (2.0, 8.0),
            "gemini-2.5-flash": (0.15, 0.6),
            "gemini-2.5-pro": (1.25, 10.0),
            "claude-3-5-haiku-latest": (0.8, 4.0),
            # Free Cloud / Local: costo cero (capa gratuita o inferencia propia).
            "gemini-3-flash-preview": (0.0, 0.0),
            "gemini-3.5-flash": (0.0, 0.0),
            "gemini-3.5-flash-lite": (0.0, 0.0),
            "openai/gpt-oss-120b": (0.0, 0.0),
            "qwen/qwen3.8-27b": (0.0, 0.0),
            "qwen2.5:7b": (0.0, 0.0),
        }
    )
    # LLM_EXTRA_PRICES_PER_MTOK: precios de modelos externos (OpenAI-compatible, Ollama...).
    # JSON {"modelo": [entrada, salida]} en USD por millón de tokens; >= 0 (0.0 = modelo local).
    # Se fusiona sobre la tabla base (el override gana si repite un modelo).
    llm_extra_prices_per_mtok: dict[ModelName, tuple[Price, Price]] = Field(default_factory=dict)

    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = OPENAI_EMBEDDING_MODEL
    # Debe coincidir con `vector(1536)` de db/schema.sql (se envía como `dimensions`).
    embedding_dims: int = Field(default=EMBEDDING_SCHEMA_DIMS, ge=1, le=2000)
    gemini_embedding_model: str = GEMINI_EMBEDDING_MODEL
    # TLS con el almacén del sistema (truststore, proxies corporativos); nunca verify=False.
    embedding_use_system_truststore: bool = True

    # --- Redacción de PII en la frontera hacia LLM externos ----------------------------------
    # false: solo se redactan credenciales; logs y trazas se redactan SIEMPRE.
    pii_redaction_enabled: bool = True

    # --- Fase 2: presupuesto de latencia (SLA P95: 5 s estándar / 20 s agéntico) -------------
    embedding_timeout_seconds: float = Field(default=1.0, gt=0, le=30)  # por intento
    embedding_max_attempts: int = Field(default=2, ge=1, le=3)
    embedding_budget_seconds: float = Field(default=1.5, gt=0, le=30)  # total, incluye reintentos
    retrieval_budget_seconds: float = Field(default=2.5, gt=0, le=30)  # embeddings + SQL + rerank
    turn_budget_standard_seconds: float = Field(default=5.0, gt=0, le=60)
    turn_budget_agentic_seconds: float = Field(default=20.0, gt=0, le=120)

    # --- Fase 2: agente, herramientas y HITL -------------------------------------------------
    max_tool_steps: int = Field(default=5, ge=1, le=10)
    tool_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    hitl_ttl_seconds: int = Field(default=120, ge=5)
    agentic_llm_planner_enabled: bool = False

    # --- Fase 2: reranking opcional ----------------------------------------------------------
    reranker: Literal["none", "local", "cohere"] = "none"
    cohere_api_key: SecretStr = SecretStr("")
    cohere_rerank_model: str = "rerank-multilingual-v3.0"
    rerank_timeout_seconds: float = Field(default=1.5, gt=0, le=30)
    # TLS con el almacén del sistema (truststore); si no está, verify=True. Nunca verify=False.
    rerank_use_system_truststore: bool = True

    # --- Fase 2: observabilidad --------------------------------------------------------------
    # "otlp" usa OTEL_EXPORTER_OTLP_ENDPOINT / OTEL_EXPORTER_OTLP_HEADERS (p. ej. Langfuse).
    otel_exporter: Literal["none", "otlp"] = "none"
    otel_service_name: str = "whatsapp-rag-bot"

    # --- Fase 2: evaluación ------------------------------------------------------------------
    judge_model: str = "claude-3-7-sonnet-20250219"
    # Juez desacoplado: "inherit" reutiliza LLM_PROVIDER/LLM_BASE_URL/LLM_API_KEY del agente.
    judge_provider: LLMProviderKind | Literal["inherit"] = "inherit"
    judge_base_url: str = ""
    judge_api_key: SecretStr = SecretStr("")
    # Techo de salida del juez (modelos razonadores truncan con 512).
    judge_max_tokens: int = Field(default=1536, ge=256, le=8192)

    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_candidates: int = Field(default=20, ge=1, le=100)
    # RRF ponderado y menos plano (k=10): premia el primer puesto semántico sin anular el
    # match léxico exacto (lex=1 con peso 0.75 supera a vec=5).
    rrf_k: int = Field(default=10, ge=1)
    rrf_vector_weight: float = Field(default=1.0, gt=0)
    rrf_lexical_weight: float = Field(default=0.75, gt=0)
    allowed_link_domains: list[str] = Field(default_factory=list)

    webhook_max_concurrency: int = Field(default=8, ge=1, le=64)
    webhook_max_pending: int = Field(default=200, ge=1)
    shutdown_drain_seconds: float = Field(default=20.0, ge=0)
    readiness_timeout_seconds: float = Field(default=2.0, gt=0, le=10)
    in_progress_ttl_seconds: int = Field(default=120, ge=1)
    llm_total_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    llm_fallback_max_attempts: int = Field(default=1, ge=1, le=3)
    webhook_max_body_bytes: int = Field(default=65_536, ge=1_024)
    max_message_chars: int = Field(default=1_000, ge=1, le=4_096)
    idempotency_ttl_seconds: int = Field(default=86_400, ge=1)
    history_ttl_seconds: int = Field(default=3_600, ge=1)
    history_max_messages: int = Field(default=10, ge=0, le=50)
    rate_limit_user_per_minute: int = Field(default=10, ge=1)
    rate_limit_tenant_per_minute: int = Field(default=120, ge=1)

    llm_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    llm_max_tokens: int = Field(default=2048, gt=0, le=8192)
    llm_max_attempts: int = Field(default=3, ge=1, le=3)
    daily_budget_usd: float = Field(default=10.0, gt=0)
    budget_alert_threshold: float = Field(default=0.8, gt=0, le=1)

    # Marcado por `apply_llm_profile` cuando el gateway debe usar la cadena ordenada completa.
    _auto_chain: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _validate_llm_tier(self) -> "Settings":
        if self.llm_tier == "google_free" and not self.gemini_api_key.get_secret_value().strip():
            raise ValueError("LLM_TIER=google_free requiere GEMINI_API_KEY")
        return self

    @model_validator(mode="after")
    def _require_production_settings(self) -> "Settings":
        if self.app_env != "production":
            return self
        # REGLA DURA: en producción solo perfiles comerciales (sin local ni mock); la capa
        # gratuita solo con ALLOW_FREE_TIER_IN_PRODUCTION=true (MVP inicial).
        forbidden = FORBIDDEN_TIERS_IN_PRODUCTION
        if self.allow_free_tier_in_production:
            forbidden = forbidden - FREE_TIERS
        if self.llm_tier in forbidden:
            raise ValueError(f"LLM_TIER '{self.llm_tier}' está prohibido en producción")
        if self.judge_provider == "mock":
            raise ValueError("El proveedor 'mock' del juez está prohibido en producción")
        values: dict[str, str] = {
            "database_url": self.database_url,
            "redis_url": self.redis_url,
            "crm_base_url": self.crm_base_url,
            "crm_api_token": self.crm_api_token.get_secret_value(),
            "internal_alert_webhook_url": self.internal_alert_webhook_url,
            "internal_alert_secret": self.internal_alert_secret.get_secret_value(),
            "whatsapp_app_secret": self.whatsapp_app_secret.get_secret_value(),
            "whatsapp_verify_token": self.whatsapp_verify_token.get_secret_value(),
        }
        if "mock" in self.llm_providers_in_use():
            raise ValueError("El proveedor LLM 'mock' está prohibido en producción")
        missing = [name for name, value in values.items() if not value.strip()]
        if self.resolve_embedding_config().provider == "none":
            missing.append("embedding_api_key (o openai_api_key / gemini_api_key)")
        if self.uses_auto_chain():
            missing += self._missing_production_chain()
        elif self.llm_tier == "google_free":
            # Perfil explícito (solo con ALLOW_FREE_TIER_IN_PRODUCTION): `apply_llm_profile`
            # usa GEMINI_API_KEY (ya exigida por `_validate_llm_tier`); solo se valida el respaldo.
            if "llm_fallback_provider" in self.model_fields_set:
                missing += self.missing_llm_settings(role="fallback")
        else:
            missing += self.missing_llm_settings()
        if missing:
            raise ValueError(f"Faltan variables obligatorias en producción: {', '.join(missing)}")
        for name in ("crm_base_url", "internal_alert_webhook_url"):
            value = values[name]
            if not value.lower().startswith(("http://", "https://")):
                raise ValueError(f"{name} debe empezar con http:// o https://")
            if any(ch.isspace() for ch in value) or not urlparse(value).hostname:
                raise ValueError(f"{name} debe ser una URL sin espacios y con host")
        for name, url in self._openai_urls():
            if not url.lower().startswith("https://") or not urlparse(url).hostname:
                raise ValueError(f"{name} debe ser una URL https:// con host en producción")
            if any(ch.isspace() for ch in url):
                raise ValueError(f"{name} no puede contener espacios")
            if is_loopback_url(url):
                raise ValueError(f"{name} no puede apuntar a loopback en producción")
        return self

    def _missing_production_chain(self) -> list[str]:
        """Producción con cadena auto: al menos un proveedor Paid salvo
        ALLOW_FREE_TIER_IN_PRODUCTION (y entonces al menos uno Free Cloud)."""
        links = self.llm_chain_links()
        if any(link.tier == "paid" for link in links):
            return []
        if self.allow_free_tier_in_production:
            if links:
                return []
            return ["openai_api_key o anthropic_api_key (o gemini_api_key / groq_api_key)"]
        return ["openai_api_key o anthropic_api_key (proveedor Paid obligatorio)"]

    def resolve_embedding_config(self) -> EmbeddingConfig:
        """Proveedor de embeddings por credenciales presentes (siempre `embedding_dims`):

        1) `EMBEDDING_API_KEY` -> `EMBEDDING_BASE_URL` + `EMBEDDING_MODEL` (OpenAI por defecto).
        2) `OPENAI_API_KEY` -> `OPENAI_BASE_URL` + `EMBEDDING_MODEL` (text-embedding-3-large).
        3) `GEMINI_API_KEY` -> Google AI OpenAI-compatible + `GEMINI_EMBEDDING_MODEL`.
        4) Ninguna -> `provider="none"` (no configurado).
        """
        if _has(self.embedding_api_key):
            default_url = self.embedding_base_url.rstrip("/") == OPENAI_DEFAULT_BASE_URL
            return EmbeddingConfig(
                "openai" if default_url else "custom",
                self.embedding_base_url,
                self.embedding_model,
                self.embedding_dims,
                self.embedding_api_key,
            )
        if _has(self.openai_api_key):
            return EmbeddingConfig(
                "openai",
                self.openai_base_url,
                self.embedding_model,
                self.embedding_dims,
                self.openai_api_key,
            )
        if _has(self.gemini_api_key):
            return EmbeddingConfig(
                "google",
                GEMINI_OPENAI_BASE_URL,
                self.gemini_embedding_model,
                self.embedding_dims,
                self.gemini_api_key,
            )
        return EmbeddingConfig(
            "none", self.embedding_base_url, self.embedding_model, self.embedding_dims
        )

    @property
    def auto_chain_applied(self) -> bool:
        """True solo en la copia devuelta por `apply_llm_profile` con cadena auto."""
        return bool(getattr(self, "_auto_chain", False))

    def uses_auto_chain(self) -> bool:
        """`LLM_TIER=auto` sin `LLM_PROVIDER`/`LLM_FALLBACK_PROVIDER` manuales: la cadena ordenada
        Día 0 decide los proveedores. Tras `apply_llm_profile` lo indica el marcador privado."""
        if self.auto_chain_applied:
            return True
        manual = {"llm_provider", "llm_fallback_provider"} & self.model_fields_set
        return self.llm_tier == "auto" and not manual

    def llm_chain_links(self) -> list[LLMChainLink]:
        """Cadena ordenada (solo proveedores con credenciales presentes):

        1) Paid: OpenAI -> Anthropic.
        2) Free Cloud: Groq -> Google AI Studio (en producción solo con
           ALLOW_FREE_TIER_IN_PRODUCTION=true).
        3) Local: Ollama solo en local/development (o con OLLAMA_BASE_URL explícito); nunca en
           staging/production.

        Un `LLM_MODEL` explícito sustituye el modelo del primer eslabón.
        """
        links: list[LLMChainLink] = []
        if _has(self.openai_api_key):
            links.append(
                LLMChainLink(
                    "openai",
                    "openai_compatible",
                    "paid",
                    self.openai_model,
                    self.openai_base_url,
                    self.openai_api_key,
                )
            )
        if _has(self.anthropic_api_key):
            links.append(
                LLMChainLink(
                    "anthropic",
                    "anthropic",
                    "paid",
                    self.anthropic_model,
                    api_key=self.anthropic_api_key,
                )
            )
        if self.app_env != "production" or self.allow_free_tier_in_production:
            if _has(self.groq_api_key):
                links.append(
                    LLMChainLink(
                        "groq",
                        "openai_compatible",
                        "free_cloud",
                        self.groq_model,
                        GROQ_OPENAI_BASE_URL,
                        self.groq_api_key,
                    )
                )
            if _has(self.gemini_api_key):
                links.append(
                    LLMChainLink(
                        "google",
                        "openai_compatible",
                        "free_cloud",
                        GEMINI_AGENT_MODEL,
                        GEMINI_OPENAI_BASE_URL,
                        self.gemini_api_key,
                    )
                )
        local_env = self.app_env in ("local", "development")
        never_local = self.app_env in ("staging", "production")
        if not never_local and (local_env or self.ollama_base_url.strip()):
            links.append(
                LLMChainLink(
                    "ollama",
                    "openai_compatible",
                    "local",
                    OLLAMA_DEFAULT_MODEL,
                    self.ollama_base_url.strip() or OLLAMA_OPENAI_BASE_URL,
                    SecretStr(OLLAMA_PLACEHOLDER_API_KEY),
                )
            )
        if links and "llm_model" in self.model_fields_set and self.llm_model.strip():
            links[0] = replace(links[0], model=self.llm_model.strip())
        return links

    @property
    def effective_llm_prices(self) -> dict[str, tuple[float, float]]:
        """Tabla base de precios + override de modelos externos (el override gana)."""
        return {**self.llm_prices_per_mtok, **self.llm_extra_prices_per_mtok}

    def _fallback_configured(self) -> bool:
        return self.llm_fallback_provider != "none" and bool(self.llm_fallback_model)

    def llm_models_without_price(
        self, *extra_models: str, role: LLMRole | None = None
    ) -> list[str]:
        """Modelos configurados (o pedidos) sin precio. `role=None` valida ambos roles."""
        models: list[str] = []
        if role != "fallback":
            models.append(self.llm_model)
        models.extend(extra_models)
        if role != "primary" and self._fallback_configured():
            models.append(self.llm_fallback_model)
        prices = self.effective_llm_prices
        return [m for m in dict.fromkeys(models) if m and m not in prices]

    def llm_providers_in_use(self, role: LLMRole | None = None) -> set[str]:
        used: set[str] = set()
        if role != "fallback":
            used.add(self.llm_provider)
        if role != "primary" and self._fallback_configured():
            used.add(self.llm_fallback_provider)
        return used

    def _fallback_is(self, kind: str) -> bool:
        return bool(self.llm_fallback_model) and self.llm_fallback_provider == kind

    def _openai_urls(self) -> list[tuple[str, str]]:
        urls: list[tuple[str, str]] = []
        if self.llm_provider == "openai_compatible":
            urls.append(("llm_base_url", self.llm_base_url))
        if self._fallback_is("openai_compatible"):
            urls.append(("llm_fallback_base_url", self.llm_fallback_base_url))
        if self.judge_provider == "openai_compatible":
            urls.append(("judge_base_url", self.judge_base_url))
        return urls

    def has_paid_llm_credentials(self) -> bool:
        """Credenciales comerciales explícitas: OpenAI, Anthropic, o openai_compatible con URL +
        clave."""
        if _has(self.anthropic_api_key) or _has(self.openai_api_key):
            return True
        return (
            self.llm_provider == "openai_compatible"
            and bool(self.llm_base_url.strip())
            and bool(self.llm_api_key.get_secret_value().strip())
        )

    def resolve_llm_tier(self) -> ResolvedLLMTier:
        """Perfil efectivo. Con `LLM_TIER=auto` y cadena Día 0 (sin `LLM_PROVIDER` manual) es el
        perfil del PRIMER eslabón de `llm_chain_links()` (`explicit` si la cadena está vacía).
        Con `LLM_TIER=auto` y configuración manual la prioridad es:

        a) `paid` si hay credenciales comerciales explícitas;
        b) `explicit` si el usuario fijó `LLM_PROVIDER` (se respeta su configuración manual);
        c) `google_free` si `APP_ENV != production` y hay `GEMINI_API_KEY`;
        d) `ollama` si `APP_ENV` es local/development y no hay ninguna clave cloud;
        e) `explicit` en otro caso (la validación normal reporta lo que falte).
        """
        if self.llm_tier != "auto":
            return self.llm_tier
        if self.uses_auto_chain():
            links = self.llm_chain_links()
            return links[0].resolved_tier if links else "explicit"
        if self.has_paid_llm_credentials():
            return "paid"
        if "llm_provider" in self.model_fields_set:
            return "explicit"
        has_gemini = bool(self.gemini_api_key.get_secret_value().strip())
        if self.app_env != "production" and has_gemini:
            return "google_free"
        cloud_keys = (self.llm_api_key, self.llm_fallback_api_key, self.gemini_api_key)
        no_cloud_keys = not any(k.get_secret_value().strip() for k in cloud_keys)
        if self.app_env in ("local", "development") and no_cloud_keys:
            return "ollama"
        return "explicit"

    def missing_llm_settings(self, role: LLMRole | None = None) -> list[str]:
        """Variables de credenciales/URL que faltan según los proveedores elegidos.

        `role=None` valida primario y respaldo; `"primary"`/`"fallback"` solo el rol indicado
        (con `"fallback"`, un respaldo ausente se reporta explícitamente como faltante).
        """
        missing: list[str] = []
        if role == "fallback":
            if self.llm_fallback_provider == "none":
                missing.append("llm_fallback_provider")
            if not self.llm_fallback_model.strip():
                missing.append("llm_fallback_model")
            if missing:
                return missing
        if "anthropic" in self.llm_providers_in_use(role) and not (
            self.anthropic_api_key.get_secret_value().strip()
        ):
            missing.append("anthropic_api_key")
        if role != "fallback" and self.llm_provider == "openai_compatible":
            if not self.llm_base_url.strip():
                missing.append("llm_base_url")
            if not self.llm_api_key.get_secret_value().strip():
                missing.append("llm_api_key")
        if role != "primary" and self._fallback_is("openai_compatible"):
            if not self.llm_fallback_base_url.strip():
                missing.append("llm_fallback_base_url")
            if not self.llm_fallback_api_key.get_secret_value().strip():
                missing.append("llm_fallback_api_key")
        return missing

    @property
    def budget_alert_usd(self) -> float:
        """Gasto diario a partir del cual se alerta (80% del presupuesto por defecto)."""
        return self.daily_budget_usd * self.budget_alert_threshold


@lru_cache
def get_settings() -> Settings:
    return Settings()
