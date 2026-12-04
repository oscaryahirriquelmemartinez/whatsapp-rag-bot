"""Paso 3 · Commit 1: jerarquía de errores de dominio, semántica de reintento y re-exports."""

import pytest

import src.agents.llm as legacy
import src.llm as llm
from src.agents.llm import LLMGateway, RawCompletion
from src.llm.errors import (
    TRANSIENT_STATUS,
    BilledError,
    LLMEmptyError,
    LLMHTTPError,
    LLMRefusalError,
    LLMTransportError,
    LLMUnavailableError,
    ProviderClientError,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderSchemaError,
    ProviderTimeoutError,
    http_error,
    is_retryable,
)
from tests.test_llm import PRICES, FakeBackend

SECRET = "sk-ant-api03-SECRETO-no-debe-salir"


# ===== Jerarquía (compatibilidad con los `except` históricos) =================================


def test_new_errors_inherit_from_legacy_classes() -> None:
    assert issubclass(ProviderTimeoutError, LLMTransportError)
    assert issubclass(ProviderRateLimitError, LLMHTTPError)
    assert issubclass(ProviderHTTPError, LLMHTTPError)
    assert issubclass(ProviderClientError, LLMHTTPError)
    assert issubclass(ProviderSchemaError, BilledError)
    assert issubclass(LLMRefusalError, BilledError) and issubclass(LLMEmptyError, BilledError)
    assert not issubclass(ProviderSchemaError, (LLMHTTPError, LLMTransportError))


def test_legacy_import_paths_are_the_same_objects() -> None:
    for name in (
        "LLMHTTPError",
        "LLMTransportError",
        "LLMRefusalError",
        "LLMEmptyError",
        "LLMUnavailableError",
        "RawCompletion",
        "LLMBackend",
        "LLMCompleter",
        "Effort",
        "BilledError",
    ):
        assert getattr(legacy, name) is getattr(llm, name), name
    assert legacy._BilledError is BilledError  # noqa: SLF001


# ===== Semántica de reintento =================================================================


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_transient_statuses_are_retryable(status: int) -> None:
    error = http_error(status, provider="anthropic")
    assert is_retryable(error)
    expected = ProviderRateLimitError if status == 429 else ProviderHTTPError
    assert type(error) is expected and error.status_code == status


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 413, 422, 501])
def test_non_transient_statuses_are_not_retryable(status: int) -> None:
    error = http_error(status, provider="openai_compatible")
    assert type(error) is ProviderClientError and not is_retryable(error)


def test_timeout_is_retryable_schema_and_billed_are_not() -> None:
    assert is_retryable(ProviderTimeoutError("anthropic"))
    assert is_retryable(LLMTransportError("x"))
    for error in (ProviderSchemaError("x", 5, 5), LLMRefusalError("r"), LLMEmptyError("e")):
        assert not is_retryable(error)
    assert not is_retryable(LLMUnavailableError("x"))


def test_constructors_reject_wrong_status_class() -> None:
    with pytest.raises(ValueError):
        ProviderHTTPError(400)
    with pytest.raises(ValueError):
        ProviderHTTPError(429)  # 429 tiene su propia clase
    with pytest.raises(ValueError):
        ProviderClientError(503)
    assert TRANSIENT_STATUS == frozenset({429, 500, 502, 503, 504})


def test_rate_limit_keeps_retry_after_hint() -> None:
    error = http_error(429, provider="p", retry_after_seconds=2.5)
    assert isinstance(error, ProviderRateLimitError) and error.retry_after_seconds == 2.5


def test_schema_error_keeps_billed_tokens() -> None:
    error = ProviderSchemaError("anthropic", input_tokens=120, output_tokens=30)
    assert (error.input_tokens, error.output_tokens, error.provider) == (120, 30, "anthropic")


# ===== El gateway actual aplica esa semántica sin cambios =====================================


def _gateway(backend: FakeBackend) -> LLMGateway:
    async def no_sleep(_: float) -> None:
        return None

    return LLMGateway(
        backend,
        model="main",
        fallback_model="fb",
        prices_per_mtok=PRICES,
        max_tokens=64,
        timeout_seconds=5,
        sleep=no_sleep,
    )


OK = RawCompletion("ok", 1, 1)


@pytest.mark.parametrize(
    "error", [http_error(429), http_error(503), ProviderTimeoutError("p")], ids=str
)
async def test_gateway_retries_transient_domain_errors(error: Exception) -> None:
    backend = FakeBackend({"main": [error, OK], "fb": []})
    _, usage = await _gateway(backend).complete("s", "u")
    assert [c[0] for c in backend.calls] == ["main", "main"] and not usage.fallback_used


@pytest.mark.parametrize("status", [400, 401, 403, 422])
async def test_gateway_never_retries_client_errors(status: int) -> None:
    backend = FakeBackend({"main": [http_error(status)], "fb": [OK]})
    _, usage = await _gateway(backend).complete("s", "u")
    assert [c[0] for c in backend.calls] == ["main", "fb"]  # sin reintento: directo a fallback
    assert usage.fallback_used


# ===== Mensajes sin secretos ni payloads ======================================================


def test_messages_only_carry_type_provider_and_status() -> None:
    errors: list[Exception] = [
        http_error(429, provider="anthropic"),
        http_error(503, provider="anthropic"),
        http_error(401, provider="openai_compatible"),
        ProviderTimeoutError("anthropic"),
        ProviderSchemaError("openai_compatible", 1, 1),
    ]
    assert [str(e) for e in errors] == [
        "LLM HTTP 429 [anthropic]",
        "LLM HTTP 503 [anthropic]",
        "LLM HTTP 401 [openai_compatible]",
        "timeout [anthropic]",
        "schema_error [openai_compatible]",
    ]
    assert all(SECRET not in repr(e) for e in errors)
    assert str(LLMHTTPError(500)) == "LLM HTTP 500"  # formato histórico intacto
