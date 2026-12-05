"""Gateway de LLM agnóstico de proveedor: reintentos acotados, fallback de modelo/proveedor y costo.

Los adaptadores concretos viven en `src.llm` (Anthropic, OpenAI-compatible, Mock). Este módulo
conserva la firma pública histórica de `LLMGateway` y re-exporta los nombres que ya se importaban.
"""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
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
    "LLMTransportError",
    "LLMUnavailableError",
    "RawCompletion",
    "_BilledError",
]

logger = get_logger("whatsapp_rag_bot.llm")

_MIN_ATTEMPT_SECONDS = 0.001


@dataclass
class _Ledger:
    wasted: float = 0.0  # costo de intentos facturados sin texto útil (refusal / vacío / esquema)


@dataclass(frozen=True)
class _Leg:
    backend: LLMBackend
    model: str
    provider: str
    attempts: int


def _provider_name(backend: LLMBackend) -> str:
    name = getattr(backend, "name", None)
    return name if isinstance(name, str) and name else "unknown"


class LLMGateway:
    def __init__(
        self,
        backend: LLMBackend,
        *,
        model: str,
        fallback_model: str | None,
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
    ) -> None:
        """`fallback_backend`: proveedor del modelo de respaldo (por defecto, el mismo `backend`).
        `primary_budget_fraction`: fracción máxima del deadline que puede consumir el primario
        para que el respaldo siempre conserve tiempo (None = sin sub-deadline, comportamiento
        histórico)."""
        missing = [m for m in (model, fallback_model) if m and m not in prices_per_mtok]
        if missing:
            raise ValueError(f"faltan precios en llm_prices_per_mtok para: {', '.join(missing)}")
        if max_tokens <= 0 or timeout_seconds <= 0:
            raise ValueError("max_tokens y timeout_seconds deben ser explícitos y positivos")
        if fallback_backend is not None and not fallback_model:
            raise ValueError("fallback_backend requiere fallback_model")
        if primary_budget_fraction is not None and not 0 < primary_budget_fraction <= 1:
            raise ValueError("primary_budget_fraction debe estar en (0, 1]")
        self._backend = backend
        self._fallback_backend = fallback_backend or backend
        self._model = model
        self._fallback = fallback_model
        self._prices = prices_per_mtok
        self._max_tokens = max_tokens
        self._timeout = timeout_seconds
        self._effort = effort
        self._attempts = min(max_attempts, MAX_ATTEMPTS)
        self._fallback_attempts = min(fallback_max_attempts, MAX_ATTEMPTS)
        self._deadline = total_timeout_seconds
        self._primary_fraction = primary_budget_fraction
        self._sleep = sleep
        self._rng = rng

    def cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price_in, price_out = self._prices[model]
        return (input_tokens * price_in + output_tokens * price_out) / 1_000_000

    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]:
        """Completa con deadline TOTAL compartido entre reintentos y fallback.

        `budget_seconds` es lo que queda del turno; el deadline efectivo es el menor de ambos.
        """
        ledger = _Ledger()
        deadline = self._deadline if budget_seconds is None else min(self._deadline, budget_seconds)
        if deadline <= 0:
            raise LLMUnavailableError("sin presupuesto de tiempo para el LLM")
        started = time.monotonic()
        try:
            async with asyncio.timeout(deadline):
                return await self._complete(system, user, ledger, started, started + deadline)
        except TimeoutError:
            logger.warning("llm_deadline_exceeded", extra={"deadline_s": round(deadline, 3)})
            raise LLMUnavailableError("deadline total excedido", ledger.wasted) from None

    def _legs(self) -> list[_Leg]:
        legs = [_Leg(self._backend, self._model, _provider_name(self._backend), self._attempts)]
        if self._fallback:
            backend = self._fallback_backend
            legs.append(
                _Leg(backend, self._fallback, _provider_name(backend), self._fallback_attempts)
            )
        return legs

    async def _complete(
        self, system: str, user: str, ledger: _Ledger, started: float, deadline_at: float
    ) -> tuple[str, LLMUsage]:
        legs = self._legs()
        for position, leg in enumerate(legs):
            has_next = position + 1 < len(legs)
            try:
                if position == 0 and has_next and self._primary_fraction is not None:
                    # El primario no puede agotar el turno: el respaldo conserva su parte.
                    # Sin respaldo, el primario dispone del 100% del deadline (rama `else`).
                    share = (deadline_at - started) * self._primary_fraction
                    async with asyncio.timeout(share):
                        raw = await self._with_retries(leg, system, user, started + share)
                else:
                    raw = await self._with_retries(leg, system, user, deadline_at)
            except TimeoutError:
                logger.warning(
                    "llm_model_failed",
                    extra={
                        "provider": leg.provider,
                        "llm_model": leg.model,
                        "error_type": "PrimaryBudgetExceeded",
                    },
                )
                continue
            except (LLMHTTPError, LLMTransportError, BilledError) as exc:
                # BilledError cubre LLMRefusalError, LLMEmptyError y ProviderSchemaError:
                # no se reintentan en el mismo modelo, se cobran y se pasa al respaldo.
                if isinstance(exc, BilledError):
                    ledger.wasted += self.cost_usd(leg.model, exc.input_tokens, exc.output_tokens)
                logger.warning(
                    "llm_model_failed",
                    extra={
                        "provider": leg.provider,
                        "llm_model": leg.model,
                        "error_type": type(exc).__name__,
                    },
                )
                continue
            usage = LLMUsage(
                model=leg.model,
                input_tokens=raw.input_tokens,
                output_tokens=raw.output_tokens,
                cost_usd=self.cost_usd(leg.model, raw.input_tokens, raw.output_tokens)
                + ledger.wasted,
                fallback_used=position > 0,
                provider=leg.provider,
                latency_ms=round((time.monotonic() - started) * 1000, 1),
                ttft_ms=None,  # sin streaming: no hay TTFT medible
            )
            return raw.text, usage
        raise LLMUnavailableError("modelo principal y fallback fallaron", ledger.wasted)

    async def _with_retries(
        self, leg: _Leg, system: str, user: str, deadline_at: float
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
                if not retryable or attempt >= leg.attempts:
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
