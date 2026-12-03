import pytest
from pydantic import ValidationError

from src.config import Settings

REQUIRED = {
    "DATABASE_URL": "postgresql://db/x",
    "REDIS_URL": "redis://r:6379/0",
    "CRM_API_TOKEN": "tok",
    "INTERNAL_ALERT_SECRET": "sec",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [*REQUIRED, "APP_ENV"]:
        monkeypatch.delenv(name, raising=False)


def test_local_allows_missing_values() -> None:
    assert Settings(_env_file=None).app_env == "local"  # type: ignore[call-arg]


def test_production_fails_fast_when_all_missing() -> None:
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]
    message = str(exc.value)
    for name in ("database_url", "redis_url", "crm_api_token", "internal_alert_secret"):
        assert name in message


@pytest.mark.parametrize(
    "missing", ["database_url", "redis_url", "crm_api_token", "internal_alert_secret"]
)
def test_production_fails_when_any_single_value_missing(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    for name, value in REQUIRED.items():
        if name.lower() != missing:
            monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError, match=missing):
        Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]


def test_production_ok_with_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in REQUIRED.items():
        monkeypatch.setenv(name, value)
    settings = Settings(_env_file=None, app_env="production")  # type: ignore[call-arg]
    assert settings.crm_api_token.get_secret_value() == "tok"
