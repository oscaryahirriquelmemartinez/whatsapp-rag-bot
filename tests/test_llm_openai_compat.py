"""Paso 3 · Adaptador OpenAI-compatible (httpx): mapeo de errores, validación y seguridad."""

import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from src.llm.errors import (
    LLMEmptyError,
    LLMRefusalError,
    LLMTransportError,
    ProviderClientError,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderSchemaError,
    ProviderTimeoutError,
    is_retryable,
)
from src.llm.openai_compat import OpenAICompatibleProvider
from src.llm.types import ToolSpec

KEY = "sk-proj-SECRETO-nunca-en-logs-1234567890"
BASE = "https://llm.test/v1"

Handler = Callable[[httpx.Request], httpx.Response]


def ok_body(
    content: str | None = "hola", tool_calls: list[dict[str, Any]] | None = None, **extra: Any
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop", **extra}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        "system_fingerprint": "campo-desconocido-se-ignora",
    }


class Recorder:
    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)


def provider(handler: Handler) -> tuple[OpenAICompatibleProvider, Recorder]:
    recorder = Recorder(handler)
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorder), base_url=BASE)
    return OpenAICompatibleProvider(BASE, KEY, client=client), recorder


async def call(p: OpenAICompatibleProvider, **kwargs: Any) -> Any:
    params: dict[str, Any] = {
        "model": "gpt-test",
        "system": "sys",
        "user": "hola",
        "max_tokens": 64,
        "timeout_seconds": 2.0,
        "effort": "low",
    }
    return await p.complete(**{**params, **kwargs})


# ===== 200 válido ============================================================================


async def test_valid_200_returns_text_tokens_and_sends_explicit_limits() -> None:
    p, rec = provider(lambda _: httpx.Response(200, json=ok_body()))
    raw = await call(p)
    assert (raw.text, raw.input_tokens, raw.output_tokens) == ("hola", 12, 3)
    [request] = rec.requests
    body = json.loads(request.content)
    assert request.url.path == "/v1/chat/completions" and body["max_tokens"] == 64
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.extensions["timeout"]["read"] == 2.0  # timeout por petición
    assert "effort" not in body  # pista exclusiva de Anthropic


async def test_max_completion_tokens_field_is_configurable() -> None:
    rec = Recorder(lambda _: httpx.Response(200, json=ok_body()))
    client = httpx.AsyncClient(transport=httpx.MockTransport(rec), base_url=BASE)
    p = OpenAICompatibleProvider(BASE, KEY, client=client, max_tokens_field="max_completion_tokens")
    await call(p)
    body = json.loads(rec.requests[0].content)
    assert body["max_completion_tokens"] == 64 and "max_tokens" not in body


@pytest.mark.parametrize(("max_tokens", "seconds"), [(0, 1.0), (-5, 1.0), (64, 0), (64, -1)])
async def test_limits_are_mandatory(max_tokens: int, seconds: float) -> None:
    p, rec = provider(lambda _: httpx.Response(200, json=ok_body()))
    with pytest.raises(ValueError):
        await call(p, max_tokens=max_tokens, timeout_seconds=seconds)
    assert rec.requests == []  # ni siquiera sale la petición


# ===== JSON / esquema inválidos ==============================================================


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>Bad gateway</html>"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": 5}}]}),
        httpx.Response(200, json={"foo": "bar"}),
    ],
    ids=["html", "sin-choices", "content-no-str", "otro-objeto"],
)
async def test_invalid_payloads_raise_schema_error_without_body(response: httpx.Response) -> None:
    p, _ = provider(lambda _: response)
    with pytest.raises(ProviderSchemaError) as exc:
        await call(p)
    assert str(exc.value) == "schema_error [openai_compatible]" and not is_retryable(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


async def test_refusal_and_empty_are_billed_errors() -> None:
    p, _ = provider(lambda _: httpx.Response(200, json=ok_body(None, refusal=None)))
    with pytest.raises(LLMEmptyError) as empty:
        await call(p)
    assert empty.value.input_tokens == 12
    refusal = ok_body("x")
    refusal["choices"][0]["message"]["refusal"] = "no puedo"
    p, _ = provider(lambda _: httpx.Response(200, json=refusal))
    with pytest.raises(LLMRefusalError):
        await call(p)


# ===== Estados HTTP y transporte ============================================================


async def test_429_maps_to_rate_limit_with_retry_after() -> None:
    p, rec = provider(lambda _: httpx.Response(429, headers={"Retry-After": "3"}, json={}))
    with pytest.raises(ProviderRateLimitError) as exc:
        await call(p)
    assert exc.value.retry_after_seconds == 3.0 and is_retryable(exc.value)
    assert len(rec.requests) == 1  # el adaptador NO reintenta: lo hace el gateway


@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_5xx_map_to_retryable_http_error(status: int) -> None:
    p, rec = provider(lambda _: httpx.Response(status, text="upstream error"))
    with pytest.raises(ProviderHTTPError) as exc:
        await call(p)
    assert exc.value.status_code == status and is_retryable(exc.value)
    assert len(rec.requests) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_client_errors_are_not_retryable(status: int) -> None:
    body = {"error": {"message": f"Incorrect API key provided: {KEY}"}}
    p, _ = provider(lambda _: httpx.Response(status, json=body))
    with pytest.raises(ProviderClientError) as exc:
        await call(p)
    assert not is_retryable(exc.value)
    assert KEY not in str(exc.value) and KEY not in repr(exc.value)


async def test_timeout_and_transport_errors() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    p, _ = provider(slow)
    with pytest.raises(ProviderTimeoutError) as timeout:
        await call(p)
    assert is_retryable(timeout.value) and timeout.value.__cause__ is None
    p, _ = provider(down)
    with pytest.raises(LLMTransportError) as transport:
        await call(p)
    # Solo el nombre sanitizado de la causa: nunca su texto ("refused"), URL ni cabeceras.
    assert str(transport.value) == "transport [openai_compatible] cause=ConnectError"
    assert transport.value.__cause__ is None


async def test_redirects_are_not_followed() -> None:
    p, rec = provider(lambda _: httpx.Response(302, headers={"Location": "https://evil.test"}))
    with pytest.raises(ProviderClientError):
        await call(p)
    assert len(rec.requests) == 1


# ===== Secretos fuera de logs / repr ========================================================


async def test_key_never_reaches_logs_repr_or_exceptions(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    p, _ = provider(lambda _: httpx.Response(401, json={"error": KEY}))
    with pytest.raises(ProviderClientError) as exc:
        await call(p)
    assert KEY not in repr(p) and KEY not in str(exc.value)
    assert all(KEY not in r.getMessage() for r in caplog.records)


# ===== Tool-calling y salida estructurada ===================================================

TOOLS = [
    ToolSpec(
        name="crm_lookup",
        description="Busca al cliente",
        parameters={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    )
]


def tool_call(name: str = "crm_lookup", arguments: str = '{"order_id": "A-1"}') -> dict[str, Any]:
    return {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}


async def test_tool_calls_are_parsed_and_validated() -> None:
    p, rec = provider(lambda _: httpx.Response(200, json=ok_body(None, [tool_call()])))
    result = await p.generate_with_tools(
        model="m", system="s", user="u", tools=TOOLS, max_tokens=64, timeout_seconds=1.0
    )
    [call_] = result.tool_calls
    assert (call_.name, call_.arguments) == ("crm_lookup", {"order_id": "A-1"})
    sent = json.loads(rec.requests[0].content)["tools"][0]
    assert sent["type"] == "function" and sent["function"]["name"] == "crm_lookup"


@pytest.mark.parametrize(
    "bad",
    [
        tool_call(arguments="{no-json"),
        tool_call(arguments="[1, 2]"),
        tool_call(name="borrar_todo"),
        tool_call(arguments="{}"),  # falta order_id
        tool_call(arguments='{"order_id": "A", "extra": 1}'),  # additionalProperties
    ],
    ids=["json", "no-objeto", "no-ofrecida", "falta-requerido", "clave-extra"],
)
async def test_invalid_tool_calls_raise_schema_error(bad: dict[str, Any]) -> None:
    p, _ = provider(lambda _: httpx.Response(200, json=ok_body(None, [bad])))
    with pytest.raises(ProviderSchemaError) as exc:
        await p.generate_with_tools(
            model="m", system="s", user="u", tools=TOOLS, max_tokens=64, timeout_seconds=1.0
        )
    assert exc.value.input_tokens == 12  # se conservan los tokens facturados


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


async def test_structured_output_is_validated_with_pydantic() -> None:
    p, _ = provider(lambda _: httpx.Response(200, json=ok_body('```json\n{"answer": "sí"}\n```')))
    result = await p.generate_structured(
        model="m", system="s", user="u", schema=Answer, max_tokens=64, timeout_seconds=1.0
    )
    assert result.value == Answer(answer="sí") and result.input_tokens == 12
    p, _ = provider(lambda _: httpx.Response(200, json=ok_body('{"answer": "x", "hack": 1}')))
    with pytest.raises(ProviderSchemaError):
        await p.generate_structured(
            model="m", system="s", user="u", schema=Answer, max_tokens=64, timeout_seconds=1.0
        )


# ===== Ciclo de vida del cliente ============================================================


async def test_owned_client_is_closed_and_injected_client_is_not() -> None:
    owned = OpenAICompatibleProvider(BASE, KEY)
    async with owned:
        pass
    assert owned._client.is_closed  # noqa: SLF001
    injected = httpx.AsyncClient(base_url=BASE)
    p = OpenAICompatibleProvider(BASE, KEY, client=injected)
    await p.aclose()
    assert not injected.is_closed
    await injected.aclose()


async def test_owned_client_has_no_transport_retries() -> None:
    async with OpenAICompatibleProvider(BASE, KEY) as p:
        transport = p._client._transport  # noqa: SLF001
        assert isinstance(transport, httpx.AsyncHTTPTransport)
        assert transport._pool._retries == 0  # noqa: SLF001
        assert p._client.follow_redirects is False  # noqa: SLF001


def test_base_url_is_mandatory() -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleProvider("  ", KEY)
