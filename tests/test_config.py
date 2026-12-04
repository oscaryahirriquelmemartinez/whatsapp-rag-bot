import pytest
from pydantic import ValidationError

from src.config import Settings

REQUIRED = {
    "DATABASE_URL": "postgresql://db/x",
    "REDIS_URL": "redis://r:6379/0",
    "CRM_BASE_URL": "https://crm.example.com",
    "CRM_API_TOKEN": "tok",
    "INTERNAL_ALERT_WEBHOOK_URL": "https://alerts.example.com/hook",
    "INTERNAL_ALERT_SECRET": "sec",
    "WHATSAPP_APP_SECRET": "wa-secret",
    "WHATSAPP_VERIFY_TOKEN": "wa-verify",
    "ANTHROPIC_API_KEY": "ak",
    "EMBEDDING_API_KEY": "ek",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [*REQUIRED, "APP_ENV"]:
        monkeypatch.delenv(name, raising=False)


def set_required(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> None:
    for name, value in {**REQUIRED, **overrides}.items():
        monkeypatch.setenv(name, value)


def test_local_allows_missing_values() -> None:
    assert Settings(_env_file=None).app_env == "local"  # type: ignore[call-arg]


@pytest.mark.parametrize("env", ["local", "development", "staging"])
def test_valid_non_production_envs(env: str) -> None:
    assert Settings(_env_file=None, app_env=env).app_env == env  # type: ignore[call-arg,arg-type]


@pytest.mark.parametrize("env", ["prod", "Production", "PRODUCTION", "dev", ""])
def test_invalid_app_env_rejected(env: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env=env)  # type: ignore[call-arg,arg-type]


def test_invalid_app_env_from_environment_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "prod")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_production_fails_fast_when_all_missing() -> None:
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]
    message = str(exc.value)
    for name in (
        "database_url",
        "redis_url",
        "crm_base_url",
        "crm_api_token",
        "internal_alert_webhook_url",
        "internal_alert_secret",
        "whatsapp_app_secret",
        "whatsapp_verify_token",
        "anthropic_api_key",
        "embedding_api_key",
    ):
        assert name in message


@pytest.mark.parametrize("missing", [name.lower() for name in REQUIRED])
def test_production_fails_when_any_single_value_missing(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    for name, value in REQUIRED.items():
        if name.lower() != missing:
            monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError, match=missing):
        Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]


@pytest.mark.parametrize("field", ["CRM_BASE_URL", "INTERNAL_ALERT_WEBHOOK_URL"])
@pytest.mark.parametrize("bad", ["crm.example.com", "ftp://crm.example.com", "javascript:x"])
def test_production_requires_http_scheme(
    monkeypatch: pytest.MonkeyPatch, field: str, bad: str
) -> None:
    set_required(monkeypatch, **{field: bad})
    with pytest.raises(ValidationError, match=field.lower()):
        Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]


def test_production_ok_with_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    set_required(monkeypatch, CRM_BASE_URL="http://crm.internal:8080")
    settings = Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]
    assert settings.crm_api_token.get_secret_value() == "tok"
    assert settings.crm_base_url == "http://crm.internal:8080"


@pytest.mark.parametrize(
    "bad", ["https://", "http:// ", "  https://crm.example.com", "https://crm\nX: y"]
)
def test_production_rejects_degenerate_urls(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    set_required(monkeypatch, CRM_BASE_URL=bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]
