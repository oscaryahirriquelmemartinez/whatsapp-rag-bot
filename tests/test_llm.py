import httpx2
import pytest
from anthropic import AsyncAnthropic

from src.agents.llm import (
    AnthropicBackend,
    LLMEmptyError,
    LLMGateway,
    LLMHTTPError,
    LLMRefusalError,
    LLMTransportError,
    LLMUnavailableError,
    RawCompletion,
)

PRICES = {"main": (4.0, 20.0), "fb": (2.0, 10.0)}


class FakeBackend:
    def __init__(self, script: dict[str, list[object]]) -> None:
        self.script = script
        self.calls: list[tuple[str, int, float, str]] = []

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        timeout_seconds: float,
        effort: str,
    ) -> RawCompletion:
        self.calls.append((model, max_tokens, timeout_seconds, effort))
        step = self.script[model].pop(0)
        if isinstance(step, Exception):
            raise step
        assert isinstance(step, RawCompletion)
        return step


def gateway(backend: FakeBackend, delays: list[float] | None = None) -> LLMGateway:
    async def record(delay: float) -> None:
        if delays is not None:
            delays.append(delay)

    return LLMGateway(
        backend,
        model="main",
        fallback_model="fb",
        prices_per_mtok=PRICES,
        max_tokens=512,
        timeout_seconds=7.0,
        sleep=record,
        rng=lambda: 1.0,
    )


OK = RawCompletion("hola", 1_000, 500)


@pytest.mark.parametrize("status", [429, 503])
async def test_retries_retryable_status_then_succeeds(status: int) -> None:
    delays: list[float] = []
    backend = FakeBackend({"main": [LLMHTTPError(status), LLMHTTPError(status), OK], "fb": []})
    text, usage = await gateway(backend, delays).complete("s", "u")
    assert text == "hola" and usage.model == "main" and not usage.fallback_used
    assert len(backend.calls) == 3
    assert delays == [0.5, 1.0]  # backoff exponencial con full jitter (rng=1.0)
    assert all(c[1:] == (512, 7.0, "low") for c in backend.calls)  # max_tokens/timeout explícitos
    assert usage.cost_usd == pytest.approx((1_000 * 4 + 500 * 20) / 1_000_000)


async def test_falls_back_to_other_model_after_3_failed_attempts() -> None:
    backend = FakeBackend(
        {"main": [LLMHTTPError(503)] * 3, "fb": [OK]},
    )
    _, usage = await gateway(backend).complete("s", "u")
    assert [c[0] for c in backend.calls] == ["main", "main", "main", "fb"]
    assert usage.model == "fb" and usage.fallback_used
    assert usage.cost_usd == pytest.approx((1_000 * 2 + 500 * 10) / 1_000_000)


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_client_errors_not_retried_but_use_fallback(status: int) -> None:
    backend = FakeBackend({"main": [LLMHTTPError(status)], "fb": [OK]})
    _, usage = await gateway(backend).complete("s", "u")
    assert [c[0] for c in backend.calls] == ["main", "fb"]
    assert usage.fallback_used


@pytest.mark.parametrize("error", [LLMRefusalError("r"), LLMEmptyError("e")])
async def test_refusal_or_empty_goes_straight_to_fallback(error: Exception) -> None:
    backend = FakeBackend({"main": [error], "fb": [OK]})
    await gateway(backend).complete("s", "u")
    assert [c[0] for c in backend.calls] == ["main", "fb"]


async def test_transport_errors_are_retried() -> None:
    backend = FakeBackend({"main": [LLMTransportError("t"), OK], "fb": []})
    await gateway(backend).complete("s", "u")
    assert len(backend.calls) == 2


async def test_unavailable_when_both_models_fail() -> None:
    backend = FakeBackend({"main": [LLMHTTPError(500)] * 3, "fb": [LLMHTTPError(500)] * 3})
    with pytest.raises(LLMUnavailableError):
        await gateway(backend).complete("s", "u")
    # 3 intentos en el primario + 1 en el fallback (menos amplificación de latencia)
    assert len(backend.calls) == 4


def _anthropic_backend(handler: httpx2.MockTransport) -> AnthropicBackend:
    client = AsyncAnthropic(
        api_key="test-key", max_retries=0, http_client=httpx2.AsyncClient(transport=handler)
    )
    return AnthropicBackend("test-key", client=client)


def _message(stop_reason: str = "end_turn", text: str = "ok") -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-haiku-20241022",
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


async def _call(backend: AnthropicBackend) -> RawCompletion:
    return await backend.complete(
        model="claude-3-5-haiku-20241022",
        system="s",
        user="u",
        max_tokens=100,
        timeout_seconds=5,
        effort="low",
    )


async def test_anthropic_backend_success_sends_explicit_limits() -> None:
    import json

    seen: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(200, json=_message())

    raw = await _call(_anthropic_backend(httpx2.MockTransport(handler)))
    assert raw == RawCompletion("ok", 11, 7)
    assert seen[0]["max_tokens"] == 100 and seen[0]["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("status", [429, 503, 400])
async def test_anthropic_backend_translates_http_errors(status: int) -> None:
    def handler(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status, json={"type": "error", "error": {"type": "api_error", "message": "x"}}
        )

    with pytest.raises(LLMHTTPError) as exc:
        await _call(_anthropic_backend(httpx2.MockTransport(handler)))
    assert exc.value.status_code == status


async def test_anthropic_backend_translates_timeouts_refusals_and_empty() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(LLMTransportError):
        await _call(_anthropic_backend(httpx2.MockTransport(timeout)))

    def refusal(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_message("refusal", ""))

    with pytest.raises(LLMRefusalError):
        await _call(_anthropic_backend(httpx2.MockTransport(refusal)))

    def empty(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_message("max_tokens", ""))

    with pytest.raises(LLMEmptyError):
        await _call(_anthropic_backend(httpx2.MockTransport(empty)))
