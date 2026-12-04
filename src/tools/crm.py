"""Clientes CRM y alertas internas: asíncronos, con timeout, reintentos y circuit breaker."""

import asyncio
import hashlib
import hmac
import time
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any, Literal, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.schemas.chat import HandoffData
from src.tools.http import RETRYABLE_STATUS, send_with_retry

T = TypeVar("T")


class LeadProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phone: str
    nombre: str | None = None
    correo: str | None = None
    nombre_de_la_agencia: str | None = None
    manager: str | None = None
    numero_de_pedido: str | None = None

    def to_handoff_data(self) -> HandoffData:
        return HandoffData(
            nombre=self.nombre,
            correo=self.correo,
            nombre_de_la_agencia=self.nombre_de_la_agencia,
            manager=self.manager,
            numero_de_pedido=self.numero_de_pedido,
        )


class SupportTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    phone: str
    language: Literal["es", "en"]
    summary: str
    handoff: HandoffData
    after_hours: bool = False
    idempotency_key: str | None = None


class SupportTicketResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    status: str = "open"


class SupervisorAlertPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    reason: str
    severity: Literal["info", "warning", "critical"] = "warning"
    ticket_id: str | None = None
    summary: str = ""


ORDER_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9-]{2,31}$"


class CancelOrderRequest(BaseModel):
    """Acción destructiva: solo se ejecuta tras confirmación humana explícita (HITL)."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    phone: str
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    reason: str | None = Field(default=None, max_length=200)
    idempotency_key: str | None = None


class CancelOrderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    status: str


class CRMClient(Protocol):
    async def get_lead_profile(self, phone: str) -> LeadProfile | None: ...

    async def create_support_ticket(
        self, request: SupportTicketRequest
    ) -> SupportTicketResponse: ...

    async def cancel_order(self, request: CancelOrderRequest) -> CancelOrderResponse: ...


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """El circuit breaker está abierto: la llamada no se intentó."""


class AsyncCircuitBreaker:
    """Abre tras N fallos consecutivos; en HALF_OPEN permite una sola sonda en vuelo."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = failure_threshold
        self._recovery = recovery_timeout
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False
        self._epoch = 0  # cambia en cada apertura/cierre

    @property
    def state(self) -> CircuitState:
        if self._opened_at is None:
            return CircuitState.CLOSED
        if self._clock() - self._opened_at >= self._recovery:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    async def call(self, func: Callable[[], Awaitable[T]]) -> T:
        state = self.state
        if state is CircuitState.OPEN:
            raise CircuitOpenError("circuit breaker abierto")
        is_probe = state is CircuitState.HALF_OPEN
        if is_probe:
            if self._probe_in_flight:
                raise CircuitOpenError("sonda en vuelo: circuit breaker en HALF_OPEN")
            self._probe_in_flight = True
        epoch = self._epoch
        try:
            result = await func()
        except asyncio.CancelledError:
            # Ni abre ni cierra: solo libera la sonda para que otra pueda intentarlo.
            if is_probe:
                self._probe_in_flight = False
            raise
        except Exception:
            if is_probe:
                self._probe_in_flight = False
                self._open()
            elif epoch == self._epoch:  # ignora fallos de llamadas de una época anterior
                self._failures += 1
                if self._failures >= self._threshold:
                    self._open()
            raise
        if is_probe or self._opened_at is None:
            self._failures = 0
            self._opened_at = None
            self._probe_in_flight = False
            self._epoch += 1
        return result

    def _open(self) -> None:
        self._opened_at = self._clock()
        self._epoch += 1


class HttpCRMClient:
    def __init__(
        self,
        base_url: str,
        api_token: str,
        *,
        timeout_seconds: float = 10.0,
        client: httpx.AsyncClient | None = None,
        breaker: AsyncCircuitBreaker | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = client or httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(timeout_seconds)
        )
        self._headers = {"Authorization": f"Bearer {api_token}"}
        self._breaker = breaker or AsyncCircuitBreaker()
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        extra_headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        headers = {**self._headers, **(extra_headers or {})}

        async def attempt() -> httpx.Response:
            response = await send_with_retry(
                self._client, method, path, headers=headers, sleep=self._sleep, **kwargs
            )
            if response.status_code in RETRYABLE_STATUS:
                response.raise_for_status()
            return response

        return await self._breaker.call(attempt)

    async def get_lead_profile(self, phone: str) -> LeadProfile | None:
        response = await self._request("GET", "/leads", params={"phone": phone})
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return LeadProfile.model_validate(response.json())

    async def cancel_order(self, request: CancelOrderRequest) -> CancelOrderResponse:
        key = request.idempotency_key or str(uuid.uuid4())
        response = await self._request(
            "POST",
            f"/orders/{request.order_id}/cancel",
            extra_headers={"Idempotency-Key": key},
            json=request.model_dump(mode="json", exclude={"idempotency_key", "order_id"}),
        )
        response.raise_for_status()
        return CancelOrderResponse.model_validate(response.json())

    async def create_support_ticket(self, request: SupportTicketRequest) -> SupportTicketResponse:
        # La clave se fija UNA vez: todos los reintentos envían el mismo Idempotency-Key.
        key = request.idempotency_key or str(uuid.uuid4())
        response = await self._request(
            "POST",
            "/tickets",
            extra_headers={"Idempotency-Key": key},
            json=request.model_dump(mode="json", exclude={"idempotency_key"}),
        )
        response.raise_for_status()
        return SupportTicketResponse.model_validate(response.json())


class SignedWebhookAlertClient:
    def __init__(
        self,
        webhook_url: str,
        secret: str,
        *,
        timeout_seconds: float = 10.0,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._url = webhook_url
        self._secret = secret.encode()
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._sleep = sleep
        self._clock = clock

    @staticmethod
    def sign(secret: bytes, timestamp: str, body: bytes) -> str:
        message = timestamp.encode() + b"." + body
        return hmac.new(secret, message, hashlib.sha256).hexdigest()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def send(self, payload: SupervisorAlertPayload) -> None:
        body = payload.model_dump_json().encode()
        timestamp = str(int(self._clock()))
        headers = {
            "Content-Type": "application/json",
            "X-Timestamp": timestamp,
            "X-Signature": f"sha256={self.sign(self._secret, timestamp, body)}",
        }
        response = await send_with_retry(
            self._client, "POST", self._url, headers=headers, content=body, sleep=self._sleep
        )
        response.raise_for_status()


class StubCRMClient:
    """CRM determinista en memoria para tests."""

    def __init__(self, profiles: dict[str, LeadProfile] | None = None) -> None:
        self.profiles = profiles or {}
        self.tickets: list[SupportTicketRequest] = []
        self.cancellations: list[CancelOrderRequest] = []

    async def get_lead_profile(self, phone: str) -> LeadProfile | None:
        return self.profiles.get(phone)

    async def create_support_ticket(self, request: SupportTicketRequest) -> SupportTicketResponse:
        self.tickets.append(request)
        return SupportTicketResponse(ticket_id=f"TCK-{len(self.tickets):04d}")

    async def cancel_order(self, request: CancelOrderRequest) -> CancelOrderResponse:
        self.cancellations.append(request)
        return CancelOrderResponse(order_id=request.order_id, status="cancelled")
