"""Configuración de la aplicación leída exclusivamente desde variables de entorno."""

from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    llm_model: str = "claude-opus-5-5"
    llm_fallback_model: str = "claude-sonnet-5-5"
    llm_effort: Literal["low", "medium", "high"] = "low"
    # USD por millón de tokens (entrada, salida) por modelo.
    llm_prices_per_mtok: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "claude-opus-5-5": (4.0, 20.0),
            "claude-sonnet-5-5": (2.0, 10.0),
            "claude-haiku-5-5": (0.1, 0.5),
            "claude-fable-5-2": (8.0, 40.0),
        }
    )

    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = Field(default=1536, ge=1, le=2000)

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

    # --- Fase 2: observabilidad --------------------------------------------------------------
    # "otlp" usa OTEL_EXPORTER_OTLP_ENDPOINT / OTEL_EXPORTER_OTLP_HEADERS (p. ej. Langfuse).
    otel_exporter: Literal["none", "otlp"] = "none"
    otel_service_name: str = "whatsapp-rag-bot"

    # --- Fase 2: evaluación ------------------------------------------------------------------
    judge_model: str = "claude-fable-5-2"

    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_candidates: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    allowed_link_domains: list[str] = Field(default_factory=list)

    webhook_max_concurrency: int = Field(default=8, ge=1, le=64)
    webhook_max_pending: int = Field(default=200, ge=1)
    shutdown_drain_seconds: float = Field(default=20.0, ge=0)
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

    @model_validator(mode="after")
    def _require_production_settings(self) -> "Settings":
        if self.app_env != "production":
            return self
        values: dict[str, str] = {
            "database_url": self.database_url,
            "redis_url": self.redis_url,
            "crm_base_url": self.crm_base_url,
            "crm_api_token": self.crm_api_token.get_secret_value(),
            "internal_alert_webhook_url": self.internal_alert_webhook_url,
            "internal_alert_secret": self.internal_alert_secret.get_secret_value(),
            "whatsapp_app_secret": self.whatsapp_app_secret.get_secret_value(),
            "whatsapp_verify_token": self.whatsapp_verify_token.get_secret_value(),
            "anthropic_api_key": self.anthropic_api_key.get_secret_value(),
            "embedding_api_key": self.embedding_api_key.get_secret_value(),
        }
        missing = [name for name, value in values.items() if not value.strip()]
        if missing:
            raise ValueError(f"Faltan variables obligatorias en producción: {', '.join(missing)}")
        for name in ("crm_base_url", "internal_alert_webhook_url"):
            value = values[name]
            if not value.lower().startswith(("http://", "https://")):
                raise ValueError(f"{name} debe empezar con http:// o https://")
            if any(ch.isspace() for ch in value) or not urlparse(value).hostname:
                raise ValueError(f"{name} debe ser una URL sin espacios y con host")
        return self

    @property
    def budget_alert_usd(self) -> float:
        """Gasto diario a partir del cual se alerta (80% del presupuesto por defecto)."""
        return self.daily_budget_usd * self.budget_alert_threshold


@lru_cache
def get_settings() -> Settings:
    return Settings()
