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

    llm_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    llm_max_tokens: int = Field(default=1024, gt=0, le=8192)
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
