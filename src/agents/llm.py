"""Gateway de LLM agnóstico de proveedor: reintentos acotados, cadena de respaldo y costo.

Los adaptadores concretos viven en `src.llm` (Anthropic, OpenAI-compatible, Mock). Este módulo
conserva la firma pública histórica de `LLMGateway` (`backend` + `fallback_model` /
`fallback_backend`) y añade `chain`: una secuencia ordenada de `LLMTarget`.

Resiliencia (sin latencia en cascada):
- Máx. 3 intentos por proveedor con backoff exponencial + jitter, solo en errores transitorios
  (429/500/502/503/504, timeout, transporte). El primer eslabón efectivo usa `max_attempts`;
  los siguientes `fallback_max_attempts` (salvo `LLMTarget.max_attempts`).
- Deadline TOTAL compartido por toda la cadena; antes de saltar al siguiente eslabón deben
  quedar al menos `min_fallback_budget_seconds`, o se aborta respetando el SLA.
- Cooldown en memoria por proveedor/modelo: un 429 (Retry-After o `cooldown_seconds`) o
  `failure_threshold` fallos consecutivos lo pausan; las peticiones siguientes saltan directo al
  siguiente eslabón sano. Si todos están en cooldown se sondean en orden (nunca se queda sin
  intentar).
- Logs JSON y span OTel con `provider_used`, `model_used` y `fallback_hops`.
"""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from src.llm.anthropic_provider import AnthropicProvider
from src.llm.base import Effort, LLMBackend, LLMCompleter, RawCompletion
from src.llm.errors import (
    BilledError,
    LLMEmptyError,
    LLMHTTPError,
    LLMRefusalError,
    LLMTransportError,
    LLMUnavailableError,
    _BilledError,
)
from src.observability.logging import get_logger
from src.observability.tracing import stage
from src.schemas.agent import LLMUsage
from src.tools.http import MAX_ATTEMPTS, RETRYABLE_STATUS

AnthropicBackend = AnthropicProvider  # nombre histórico

__all__ = [
    "AnthropicBackend",
    "BilledError",
    "Effort",
    "LLMBackend",
    "LLMCompleter",
    "LLMEmptyError",
    "LLMGateway",
    "LLMHTTPError",
    "LLMRefusalError",
    "LLMTarget",
    "LLMTransportError",
    "LLMUnavailableError",
    "RawCompletion",
    "_BilledError",
]

logger = get_logger("whatsapp_rag_bot.llm")

_MIN_ATTEMPT_SECONDS = 0.001
_MAX_RETRY_AFTER_COOLDOWN = 3600.0
DEFAULT_COOLDOWN_SECONDS = 60.0
DEFAULT_FAILURE_THRESHOLD = 3


@dataclass(frozen=True)
class LLMTarget:
    """Eslabón de la cadena: backend + modelo. `provider` etiqueta logs/trazas/cooldown (por
    defecto `backend.name`); `max_attempts=None` deja que el gateway decida por posición."""

    backend: LLMBackend
    model: str
    provider: str | None = None
    max_attempts: int | None = None


@dataclass
class _Ledger:
    wasted: float = 0.0  # costo de intentos facturados sin texto útil (refusal / vacío / esquema)


@dataclass(frozen=True)
class _Leg:
    backend: LLMBackend
    model: str
    provider: str
    attempts: int | None  # None: `max_attempts` si es el primer eslabón efectivo, si no fallback


@dataclass
class _Health:
    cooldown_until: float = 0.0
    consecutive_failures: int = 0


def _provider_name(backend: LLMBackend) -> str:
    name = getattr(backend, "name", None)
    return name if isinstance(name, str) and name else "unknown"


class LLMGateway:
    def __init__(
        self,
        backend: LLMBackend | None = None,
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        prices_per_mtok: dict[str, tuple[float, float]],
        max_tokens: int,
        timeout_seconds: float,
        effort: Effort = "low",
        max_attempts: int = MAX_ATTEMPTS,
        fallback_max_attempts: int = 1,
        total_timeout_seconds: float = 20.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
        fallback_backend: LLMBackend | None = None,
        primary_budget_fraction: float | None = None,
        chain: Sequence[LLMTarget] | None = None,
        min_fallback_budget_seconds: float = 0.0,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Firma histórica: `backend` + `model` (+ `fallback_model`/`fallback_backend`).
        Nueva: `chain`, secuencia ordenada de `LLMTarget` (excluye a la histórica).

        `primary_budget_fraction`: fracción máxima del deadline que puede consumir el primer
        eslabón cuando hay respaldo (None = sin sub-deadline, comportamiento histórico).
        `min_fallback_budget_seconds`: la fábrica inyecta 1.5 s (LLM_MIN_FALLBACK_BUDGET_SECONDS);
        aquí 0.0 por defecto conserva el contrato histórico con deadlines cortos.
        `cooldown_seconds=0` desactiva el cooldown. `clock` solo afecta al cooldown (tests)."""
        if chain is not None:
            if backend is not None or model or fallback_model or fallback_backend is not None:
                raise ValueError("chain excluye backend/model/fallback_model/fallback_backend")
            legs = [
                _Leg(
                    t.backend,
                    t.model,
                    t.provider or _provider_name(t.backend),
                    None if t.max_attempts is None else min(t.max_attempts, MAX_ATTEMPTS),
                )
                for t in chain
            ]
            if not legs:
                raise ValueError("chain no puede estar vacía")
        else:
            if backend is None or not model:
                raise ValueError("backend y model son obligatorios sin chain")
            if fallback_backend is not None and not fallback_model:
                raise ValueError("fallback_backend requiere fallback_model")
            legs = [_Leg(backend, model, _provider_name(backend), None)]
            if fallback_model:
                fb = fallback_backend or backend
                legs.append(_Leg(fb, fallback_model, _provider_name(fb), None))
        missing = list(dict.fromkeys(leg.model for leg in legs if leg.model not in prices_per_mtok))
        if missing:
            raise ValueError(f"faltan precios en llm_prices_per_mtok para: {', '.join(missing)}")
        if max_tokens <= 0 or timeout_seconds <= 0:
            raise ValueError("max_tokens y timeout_seconds deben ser explícitos y positivos")
        if primary_budget_fraction is not None and not 0 < primary_budget_fraction <= 1:
            raise ValueError("primary_budget_fraction debe estar en (0, 1]")
        if min_fallback_budget_seconds < 0 or cooldown_seconds < 0 or failure_threshold < 1:
            raise ValueError("presupuesto mínimo/cooldown >= 0 y failure_threshold >= 1")
        self._legs = legs
        # Atributos históricos (compatibilidad con tests e introspección).
        self._backend = legs[0].backend
        self._model = legs[0].model
        self._fallback = legs[1].model if len(legs) > 1 else None
        self._fallback_backend = legs[1].backend if len(legs) > 1 else legs[0].backend
        self._prices = prices_per_mtok
        self._max_tokens = max_tokens
        self._timeout = timeout_seconds
        self._effort = effort
        self._attempts = min(max_attempts, MAX_ATTEMPTS)
        self._fallback_attempts = min(fallback_max_attempts, MAX_ATTEMPTS)
        self._deadline = total_timeout_seconds
        self._primary_fraction = primary_budget_fraction
        self._min_fallback_budget = min_fallback_budget_seconds
        self._cooldown = cooldown_seconds
        self._failure_threshold = failure_threshold
        self._sleep = sleep
        self._rng = rng
        self._clock = clock
        self._health: dict[tuple[str, str], _Health] = {}

    @property
    def chain(self) -> list[tuple[str, str]]:
        """(proveedor, modelo) en orden; sin backends ni credenciales."""
        return [(leg.provider, leg.model) for leg in self._legs]

    def cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price_in, price_out = self._prices[model]
        return (input_tokens * price_in + output_tokens * price_out) / 1_000_000

    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]:
        """Completa con deadline TOTAL compartido entre reintentos y toda la cadena.

        `budget_seconds` es lo que queda del turno; el deadline efectivo es el menor de ambos.
        """
        ledger = _Ledger()
        deadline = self._deadline if budget_seconds is None else min(self._deadline, budget_seconds)
        if deadline <= 0:
            raise LLMUnavailableError("sin presupuesto de tiempo para el LLM")
        started = time.monotonic()
        with stage("llm_gateway", chain_length=len(self._legs)) as span:
            try:
                async with asyncio.timeout(deadline):
                    text, usage = await self._complete(
                        system, user, ledger, started, started + deadline
                    )
            except TimeoutError:
                logger.warning("llm_deadline_exceeded", extra={"deadline_s": round(deadline, 3)})
                raise LLMUnavailableError("deadline total excedido", ledger.wasted) from None
            span.set("provider_used", usage.provider)
            span.set("model_used", usage.model)
            span.set("fallback_hops", usage.fallback_hops)
            return text, usage

    # ----- Cooldown / circuit breaker ----------------------------------------------------------

    def _health_of(self, leg: _Leg) -> _Health:
        return self._health.setdefault((leg.provider, leg.model), _Health())

    def _in_cooldown(self, leg: _Leg, now: float) -> bool:
        return self._health_of(leg).cooldown_until > now

    def _record_success(self, leg: _Leg) -> None:
        health = self._health_of(leg)
        health.consecutive_failures = 0
        health.cooldown_until = 0.0

    def _record_failure(self, leg: _Leg, exc: BaseException | None) -> None:
        health = self._health_of(leg)
        health.consecutive_failures += 1
        if self._cooldown <= 0:
            return
        pause: float | None = None
        reason = ""
        if getattr(exc, "status_code", None) == 429:
            retry_after = getattr(exc, "retry_after_seconds", None)
            pause = self._cooldown
            if isinstance(retry_after, int | float) and retry_after > 0:
                pause = min(float(retry_after), _MAX_RETRY_AFTER_COOLDOWN)
            reason = "rate_limited"
        elif health.consecutive_failures >= self._failure_threshold:
            pause, reason = self._cooldown, "consecutive_failures"
        if pause is None:
            return
        health.cooldown_until = self._clock() + pause
        health.consecutive_failures = 0  # sondeo limpio al expirar (half-open)
        logger.warning(
            "llm_provider_cooldown",
            extra={
                "provider": leg.provider,
                "llm_model": leg.model,
                "cooldown_s": round(pause, 3),
                "reason": reason,
            },
        )

    def _effective_legs(self) -> list[_Leg]:
        now = self._clock()
        healthy = [leg for leg in self._legs if not self._in_cooldown(leg, now)]
        for leg in self._legs:
            if leg not in healthy:
                logger.info(
                    "llm_provider_skipped",
                    extra={
                        "provider": leg.provider,
                        "llm_model": leg.model,
                        "reason": "cooldown",
                        "cooldown_remaining_s": round(
                            self._health_of(leg).cooldown_until - now, 3
                        ),
                    },
                )
        # Todos en cooldown: se sondean en orden en vez de fallar sin intentar.
        return healthy or list(self._legs)

    # ----- Cadena ------------------------------------------------------------------------------

    async def _complete(
        self, system: str, user: str, ledger: _Ledger, started: float, deadline_at: float
    ) -> tuple[str, LLMUsage]:
        legs = self._effective_legs()
        hops = 0
        for position, leg in enumerate(legs):
            has_next = position + 1 < len(legs)
            default_attempts = self._attempts if position == 0 else self._fallback_attempts
            attempts = leg.attempts or default_attempts
            if position > 0:
                remaining = deadline_at - time.monotonic()
                if remaining < self._min_fallback_budget:
                    # Saltar con menos de `min_fallback_budget_seconds` no da tiempo útil al
                    # siguiente proveedor: se aborta para respetar el SLA del turno.
                    logger.warning(
                        "llm_fallback_budget_exhausted",
                        extra={
                            "provider": leg.provider,
                            "llm_model": leg.model,
                            "remaining_s": round(max(remaining, 0.0), 3),
                            "fallback_hops": hops,
                        },
                    )
                    break
            try:
                if position == 0 and has_next and self._primary_fraction is not None:
                    # El primer eslabón no puede agotar el turno: el respaldo conserva su parte.
                    # Sin respaldo, dispone del 100% del deadline (rama `else`).
                    share = (deadline_at - started) * self._primary_fraction
                    async with asyncio.timeout(share):
                        raw = await self._with_retries(
                            leg, attempts, system, user, started + share
                        )
                else:
                    raw = await self._with_retries(leg, attempts, system, user, deadline_at)
            except TimeoutError:
                self._record_failure(leg, None)
                hops += 1
                self._log_failed(leg, "PrimaryBudgetExceeded", hops)
                continue
            except (LLMHTTPError, LLMTransportError, BilledError) as exc:
                # BilledError cubre LLMRefusalError, LLMEmptyError y ProviderSchemaError:
                # no se reintentan en el mismo modelo, se cobran y se pasa al respaldo.
                if isinstance(exc, BilledError):
                    ledger.wasted += self.cost_usd(leg.model, exc.input_tokens, exc.output_tokens)
                else:
                    self._record_failure(leg, exc)
                hops += 1
                self._log_failed(leg, type(exc).__name__, hops)
                continue
            self._record_success(leg)
            latency_ms = round((time.monotonic() - started) * 1000, 1)
            usage = LLMUsage(
                model=leg.model,
                input_tokens=raw.input_tokens,
                output_tokens=raw.output_tokens,
                cost_usd=self.cost_usd(leg.model, raw.input_tokens, raw.output_tokens)
                + ledger.wasted,
                fallback_used=leg is not self._legs[0],
                fallback_hops=hops,
                provider=leg.provider,
                latency_ms=latency_ms,
                ttft_ms=None,  # sin streaming: no hay TTFT medible
            )
            logger.info(
                "llm_completed",
                extra={
                    "provider_used": leg.provider,
                    "model_used": leg.model,
                    "fallback_hops": hops,
                    "latency_ms": latency_ms,
                },
            )
            return raw.text, usage
        logger.warning("llm_chain_failed", extra={"fallback_hops": hops})
        raise LLMUnavailableError("modelo principal y fallback fallaron", ledger.wasted)

    @staticmethod
    def _log_failed(leg: _Leg, error_type: str, hops: int) -> None:
        logger.warning(
            "llm_model_failed",
            extra={
                "provider": leg.provider,
                "llm_model": leg.model,
                "error_type": error_type,
                "fallback_hops": hops,
            },
        )

    async def _with_retries(
        self, leg: _Leg, attempts: int, system: str, user: str, deadline_at: float
    ) -> RawCompletion:
        """`deadline_at` es el límite de ESTE tramo (sub-deadline del primario si hay respaldo)."""
        attempt = 1
        while True:
            remaining = deadline_at - time.monotonic()
            # Cada intento respeta el deadline del tramo (nunca más que lo que queda).
            timeout = (
                self._timeout
                if remaining >= self._timeout
                else max(remaining, _MIN_ATTEMPT_SECONDS)
            )
            attempt_started = time.monotonic()
            try:
                raw = await leg.backend.complete(
                    model=leg.model,
                    system=system,
                    user=user,
                    max_tokens=self._max_tokens,
                    timeout_seconds=timeout,
                    effort=self._effort,
                )
            except (LLMHTTPError, LLMTransportError, BilledError) as exc:
                self._log_call(leg, attempt, attempt_started, type(exc).__name__)
                if isinstance(exc, BilledError):
                    raise
                status = getattr(exc, "status_code", None)
                retryable = isinstance(exc, LLMTransportError) or status in RETRYABLE_STATUS
                if not retryable or attempt >= attempts:
                    raise
                # Backoff exponencial con jitter; `Retry-After` del proveedor como mínimo.
                delay = self._rng() * min(8.0, 0.5 * 2 ** (attempt - 1))
                retry_after = getattr(exc, "retry_after_seconds", None)
                if isinstance(retry_after, int | float) and retry_after > delay:
                    delay = float(retry_after)
                if delay >= deadline_at - time.monotonic():
                    # Esperar consumiría el presupuesto del tramo: no se duerme; se pasa ya al
                    # respaldo (o se falla rápido si no lo hay).
                    logger.warning(
                        "llm_retry_skipped",
                        extra={
                            "provider": leg.provider,
                            "llm_model": leg.model,
                            "attempt": attempt,
                            "delay_s": round(delay, 3),
                        },
                    )
                    raise
            else:
                self._log_call(leg, attempt, attempt_started, "ok")
                return raw
            await self._sleep(delay)
            attempt += 1

    @staticmethod
    def _log_call(leg: _Leg, attempt: int, started: float, outcome: str) -> None:
        """Una línea por intento: solo metadatos, nunca prompts, respuestas ni credenciales."""
        logger.info(
            "llm_call",
            extra={
                "provider": leg.provider,
                "llm_model": leg.model,
                "attempt": attempt,
                "outcome": outcome,
                "latency_ms": round((time.monotonic() - started) * 1000, 1),
            },
        )
