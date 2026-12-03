import hashlib
import hmac
import json

import httpx
import pytest

from src.schemas.chat import HandoffData
from src.tools.crm import (
    AsyncCircuitBreaker,
    CircuitOpenError,
    CircuitState,
    HttpCRMClient,
    LeadProfile,
    SignedWebhookAlertClient,
    StubCRMClient,
    SupervisorAlertPayload,
    SupportTicketRequest,
)


async def no_sleep(_: float) -> None:
    return None


async def test_stub_prefills_handoff_data() -> None:
    stub = StubCRMClient(
        {"+5215512345678": LeadProfile(phone="+5215512345678", nombre="Ana", correo="a@x.com")}
    )
    profile = await stub.get_lead_profile("+5215512345678")
    assert profile is not None
    handoff = profile.to_handoff_data()
    assert handoff.nombre == "Ana"
    assert handoff.missing_fields == ["nombre_de_la_agencia", "manager", "numero_de_pedido"]
    assert await stub.get_lead_profile("+0") is None
    ticket = await stub.create_support_ticket(
        SupportTicketRequest(
            tenant_id="t1", phone="+5215512345678", language="es", summary="s", handoff=handoff
        )
    )
    assert ticket.ticket_id == "TCK-0001"


async def test_alert_is_signed_with_hmac() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        alerts = SignedWebhookAlertClient(
            "https://alerts.internal/hook", "s3cret", client=http, clock=lambda: 1_700_000_000
        )
        await alerts.send(SupervisorAlertPayload(tenant_id="t1", reason="angry_user"))

    request = captured[0]
    body = request.content
    expected = hmac.new(b"s3cret", b"1700000000." + body, hashlib.sha256).hexdigest()
    assert request.headers["X-Signature"] == f"sha256={expected}"
    assert json.loads(body)["reason"] == "angry_user"


async def test_circuit_breaker_opens_after_5_failures() -> None:
    breaker = AsyncCircuitBreaker(failure_threshold=5)

    async def boom() -> None:
        raise RuntimeError("down")

    for _ in range(5):
        assert breaker.state is CircuitState.CLOSED
        with pytest.raises(RuntimeError):
            await breaker.call(boom)
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.call(boom)


async def test_circuit_breaker_half_open_recovers() -> None:
    now = [0.0]
    breaker = AsyncCircuitBreaker(failure_threshold=1, recovery_timeout=10, clock=lambda: now[0])

    async def boom() -> None:
        raise RuntimeError("down")

    async def ok() -> str:
        return "ok"

    with pytest.raises(RuntimeError):
        await breaker.call(boom)
    assert breaker.state is CircuitState.OPEN
    now[0] = 11.0
    assert breaker.state is CircuitState.HALF_OPEN
    assert await breaker.call(ok) == "ok"
    assert breaker.state is CircuitState.CLOSED


async def test_http_client_retries_only_retryable_statuses() -> None:
    calls: list[int] = []
    statuses = [503, 429, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        status = statuses[len(calls)]
        calls.append(status)
        if status == 200:
            return httpx.Response(200, json={"phone": "+1", "nombre": "Ana"})
        return httpx.Response(status)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://crm.test")
    crm = HttpCRMClient("https://crm.test", "tok", client=http, sleep=no_sleep)
    profile = await crm.get_lead_profile("+1")
    assert profile == LeadProfile(phone="+1", nombre="Ana")
    assert len(calls) == 3
    await crm.aclose()


async def test_http_client_does_not_retry_400_and_gives_up_after_3() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400 if calls == 1 else 500)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://crm.test")
    crm = HttpCRMClient("https://crm.test", "tok", client=http, sleep=no_sleep)
    request = SupportTicketRequest(
        tenant_id="t", phone="+1", language="en", summary="s", handoff=HandoffData()
    )
    with pytest.raises(httpx.HTTPStatusError):
        await crm.create_support_ticket(request)
    assert calls == 1

    calls = 1
    with pytest.raises(httpx.HTTPStatusError):
        await crm.create_support_ticket(request)
    assert calls == 4  # 3 intentos más
    await crm.aclose()
