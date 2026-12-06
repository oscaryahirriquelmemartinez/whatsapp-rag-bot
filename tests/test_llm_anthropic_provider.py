"""Paso 3 · Adaptador Anthropic: sin reintentos propios, errores normalizados y tool-calling."""

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic

from src.agents.llm import AnthropicBackend
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.errors import (
    LLMTransportError,
    ProviderClientError,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderSchemaError,
    ProviderTimeoutError,
    is_retryable,
)
from src.llm.types import ToolSpec

KEY = "sk-ant-api03-SECRETO-nunca-en-logs"

Handler = Callable[[httpx2.Request], httpx2.Response]


def provider(handler: Handler, *, max_retries: int = 0) -> tuple[AnthropicProvider, list[Any]]:
    seen: list[Any] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return handler(request)

    client = AsyncAnthropic(
        api_key=KEY,
        max_retries=max_retries,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(record)),
    )
    return AnthropicProvider(KEY, client=client), seen


def message(content: list[dict[str, Any]], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-haiku-20241022",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 5},
    }


def error(status: int, **headers: str) -> Handler:
    body = {"type": "error", "error": {"type": "api_error", "message": f"bad key {KEY}"}}
    return lambda _: httpx2.Response(status, json=body, headers=headers)


async def call(p: AnthropicProvider) -> Any:
    return await p.complete(
        model="claude-3-5-haiku-20241022",
        system="s",
        user="u",
        max_tokens=64,
        timeout_seconds=2.0,
        effort="low",
    )


def test_legacy_name_points_to_the_new_adapter() -> None:
    assert AnthropicBackend is AnthropicProvider


async def test_injected_client_is_forced_to_zero_retries() -> None:
    p, seen = provider(error(503), max_retries=5)  # aunque el cliente venga con 5
    assert p._client.max_retries == 0  # noqa: SLF001
    with pytest.raises(ProviderHTTPError):
        await call(p)
    assert len(seen) == 1  # una sola petición: el gateway es el dueño de los reintentos


def test_owned_client_has_zero_retries_and_safe_repr() -> None:
    p = AnthropicProvider(KEY)
    assert p._client.max_retries == 0 and p.name == "anthropic"  # noqa: SLF001
    assert KEY not in repr(p)


async def test_429_keeps_retry_after_and_is_retryable() -> None:
    p, _ = provider(error(429, **{"retry-after": "4"}))
    with pytest.raises(ProviderRateLimitError) as exc:
        await call(p)
    assert exc.value.retry_after_seconds == 4.0 and is_retryable(exc.value)


@pytest.mark.parametrize(
    ("status", "kind"),
    [(500, ProviderHTTPError), (503, ProviderHTTPError), (400, ProviderClientError),
     (401, ProviderClientError), (403, ProviderClientError), (422, ProviderClientError)],
)  # fmt: skip
async def test_status_errors_are_normalized_without_leaking(status: int, kind: type) -> None:
    p, _ = provider(error(status))
    with pytest.raises(kind) as exc:
        await call(p)
    assert exc.value.status_code == status
    assert KEY not in str(exc.value) and "bad key" not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__  # sin SDK encadenado


async def test_timeouts_and_connection_errors() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    def refused(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    p, _ = provider(timeout)
    with pytest.raises(ProviderTimeoutError):
        await call(p)
    p, _ = provider(refused)
    with pytest.raises(LLMTransportError) as exc:
        await call(p)
    assert not isinstance(exc.value, ProviderTimeoutError) and is_retryable(exc.value)


async def test_limits_are_mandatory() -> None:
    p, seen = provider(lambda _: httpx2.Response(200, json=message([])))
    with pytest.raises(ValueError):
        await p.complete(
            model="m", system="s", user="u", max_tokens=0, timeout_seconds=1, effort="low"
        )
    assert seen == []


TOOLS = [
    ToolSpec(
        name="check_business_hours",
        description="Horario",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
]


async def test_native_tool_use_is_parsed_and_sent() -> None:
    reply = message(
        [
            {"type": "text", "text": "Consulto"},
            {"type": "tool_use", "id": "tu_1", "name": "check_business_hours", "input": {}},
        ],
        stop_reason="tool_use",
    )
    p, seen = provider(lambda _: httpx2.Response(200, json=reply))
    result = await p.generate_with_tools(
        model="m", system="s", user="u", tools=TOOLS, max_tokens=64, timeout_seconds=1.0
    )
    assert result.text == "Consulto" and [c.name for c in result.tool_calls] == [
        "check_business_hours"
    ]
    sent = json.loads(seen[0].content)
    assert sent["tools"][0]["name"] == "check_business_hours" and sent["max_tokens"] == 64


async def test_tool_use_outside_the_catalog_is_a_schema_error() -> None:
    reply = message([{"type": "tool_use", "id": "tu_1", "name": "borrar_todo", "input": {}}])
    p, _ = provider(lambda _: httpx2.Response(200, json=reply))
    with pytest.raises(ProviderSchemaError) as exc:
        await p.generate_with_tools(
            model="m", system="s", user="u", tools=TOOLS, max_tokens=64, timeout_seconds=1.0
        )
    assert (exc.value.input_tokens, exc.value.output_tokens) == (20, 5)
