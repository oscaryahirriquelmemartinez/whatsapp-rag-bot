import asyncio
import hashlib
import hmac
import json
import uuid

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


TRANSPORT_ERRORS = [
    httpx.ConnectError("conn"),
    httpx.ReadTimeout("slow"),
    httpx.RemoteProtocolError("proto"),
]


def make_transport_handler(
    errors: list[httpx.TransportError], ok: httpx.Response
) -> tuple[list[httpx.Request], httpx.MockTransport]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) <= len(errors):
            raise errors[len(seen) - 1]
        return ok

    return seen, httpx.MockTransport(handler)


async def test_crm_retries_connect_error_and_read_timeout() -> None:
    seen, transport = make_transport_handler(
        [httpx.ConnectError("conn"), httpx.ReadTimeout("slow")],
        httpx.Response(200, json={"phone": "+1", "nombre": "Ana"}),
    )
    http = httpx.AsyncClient(transport=transport, base_url="https://crm.test")
    crm = HttpCRMClient("https://crm.test", "tok", client=http, sleep=no_sleep)
    assert await crm.get_lead_profile("+1") == LeadProfile(phone="+1", nombre="Ana")
    assert len(seen) == 3
    await crm.aclose()


@pytest.mark.parametrize("error", TRANSPORT_ERRORS)
async def test_crm_gives_up_after_3_transport_failures(error: httpx.TransportError) -> None:
    seen, transport = make_transport_handler([error] * 5, httpx.Response(200))
    http = httpx.AsyncClient(transport=transport, base_url="https://crm.test")
    crm = HttpCRMClient("https://crm.test", "tok", client=http, sleep=no_sleep)
    with pytest.raises(type(error)):
        await crm.get_lead_profile("+1")
    assert len(seen) == 3
    await crm.aclose()


async def test_alerts_retry_connect_error_and_read_timeout() -> None:
    seen, transport = make_transport_handler(
        [httpx.ConnectError("conn"), httpx.ReadTimeout("slow")], httpx.Response(200)
    )
    async with httpx.AsyncClient(transport=transport) as http:
        alerts = SignedWebhookAlertClient(
            "https://alerts.internal/hook", "s3cret", client=http, sleep=no_sleep
        )
        await alerts.send(SupervisorAlertPayload(tenant_id="t1", reason="r"))
    assert len(seen) == 3


async def test_alerts_give_up_after_3_transport_failures() -> None:
    seen, transport = make_transport_handler([httpx.ConnectError("c")] * 5, httpx.Response(200))
    async with httpx.AsyncClient(transport=transport) as http:
        alerts = SignedWebhookAlertClient(
            "https://alerts.internal/hook", "s3cret", client=http, sleep=no_sleep
        )
        with pytest.raises(httpx.ConnectError):
            await alerts.send(SupervisorAlertPayload(tenant_id="t1", reason="r"))
    assert len(seen) == 3


async def test_backoff_uses_exponential_full_jitter() -> None:
    from src.tools.crm import send_with_retry

    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        response = await send_with_retry(
            http, "GET", "https://x.test", sleep=record, rng=lambda: 1.0, base_delay=0.5
        )
    assert response.status_code == 503
    assert delays == [0.5, 1.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_client_errors_are_never_retried(status: int) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://crm.test")
    crm = HttpCRMClient("https://crm.test", "tok", client=http, sleep=no_sleep)
    request = SupportTicketRequest(
        tenant_id="t", phone="+1", language="es", summary="s", handoff=HandoffData()
    )
    with pytest.raises(httpx.HTTPStatusError):
        await crm.create_support_ticket(request)
    assert calls == 1
    await crm.aclose()


async def test_ticket_idempotency_key_is_stable_across_retries() -> None:
    keys: list[str] = []
    bodies: list[dict[str, object]] = []
    script: list[httpx.Response | httpx.TransportError] = [
        httpx.ConnectError("c"),
        httpx.Response(503),
        httpx.Response(201, json={"ticket_id": "T-9"}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["Idempotency-Key"])
        bodies.append(json.loads(request.content))
        step = script[len(keys) - 1]
        if isinstance(step, httpx.TransportError):
            raise step
        return step

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://crm.test")
    crm = HttpCRMClient("https://crm.test", "tok", client=http, sleep=no_sleep)
    request = SupportTicketRequest(
        tenant_id="t", phone="+1", language="es", summary="s", handoff=HandoffData()
    )
    response = await crm.create_support_ticket(request)
    assert response.ticket_id == "T-9"
    assert len(keys) == 3 and len(set(keys)) == 1
    assert uuid.UUID(keys[0])  # generada con uuid4
    assert all("idempotency_key" not in body for body in bodies)

    keys.clear()
    script[:] = [httpx.Response(503), httpx.Response(201, json={"ticket_id": "T-10"})]
    explicit = request.model_copy(update={"idempotency_key": "my-key-1"})
    await crm.create_support_ticket(explicit)
    assert keys == ["my-key-1", "my-key-1"]
    await crm.aclose()


async def _open_breaker(now: list[float]) -> AsyncCircuitBreaker:
    breaker = AsyncCircuitBreaker(failure_threshold=1, recovery_timeout=10, clock=lambda: now[0])

    async def boom() -> None:
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        await breaker.call(boom)
    now[0] = 11.0
    assert breaker.state is CircuitState.HALF_OPEN
    return breaker


async def test_half_open_allows_a_single_probe() -> None:
    breaker = await _open_breaker([0.0])
    calls: list[str] = []

    async def probe() -> str:
        calls.append("run")
        await asyncio.sleep(0)
        return "ok"

    results = await asyncio.gather(
        breaker.call(probe), breaker.call(probe), return_exceptions=True
    )
    assert results[0] == "ok"
    assert isinstance(results[1], CircuitOpenError)
    assert calls == ["run"]
    assert breaker.state is CircuitState.CLOSED


async def test_half_open_failed_probe_reopens_and_releases_flag() -> None:
    now = [0.0]
    breaker = await _open_breaker(now)

    async def boom() -> None:
        raise RuntimeError("still down")

    with pytest.raises(RuntimeError):
        await breaker.call(boom)
    assert breaker.state is CircuitState.OPEN
    now[0] = 30.0
    assert breaker.state is CircuitState.HALF_OPEN

    async def ok() -> str:
        return "ok"

    assert await breaker.call(ok) == "ok"
    assert breaker.state is CircuitState.CLOSED


async def test_half_open_probe_cancellation_releases_flag_and_stays_half_open() -> None:
    breaker = await _open_breaker([0.0])
    started = asyncio.Event()

    async def hang() -> None:
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(breaker.call(hang))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert breaker.state is CircuitState.HALF_OPEN

    async def ok() -> str:
        return "ok"

    assert await breaker.call(ok) == "ok"
    assert breaker.state is CircuitState.CLOSED


async def test_stale_failure_from_previous_epoch_does_not_extend_open_window() -> None:
    now = [0.0]
    breaker = AsyncCircuitBreaker(failure_threshold=2, recovery_timeout=10, clock=lambda: now[0])
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow_fail() -> None:
        started.set()
        await release.wait()
        raise RuntimeError("late")

    async def boom() -> None:
        raise RuntimeError("down")

    stale = asyncio.create_task(breaker.call(slow_fail))
    await started.wait()
    for _ in range(2):
        with pytest.raises(RuntimeError):
            await breaker.call(boom)
    assert breaker.state is CircuitState.OPEN
    now[0] = 9.0
    release.set()
    with pytest.raises(RuntimeError):
        await stale
    now[0] = 10.5
    assert breaker.state is CircuitState.HALF_OPEN
