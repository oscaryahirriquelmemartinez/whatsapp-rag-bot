"""Gateway de LLM: SDK oficial de Anthropic, reintentos acotados, fallback de modelo y costo."""

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import anthropic

from src.observability.logging import get_logger
from src.schemas.agent import LLMUsage
from src.tools.http import MAX_ATTEMPTS, RETRYABLE_STATUS

logger = get_logger("whatsapp_rag_bot.llm")

Effort = Literal["low", "medium", "high"]


class LLMHTTPError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"LLM HTTP {status_code}")
        self.status_code = status_code


class LLMTransportError(RuntimeError):
    """Timeout o fallo de red hacia el proveedor."""


class _BilledError(RuntimeError):
    """Error tras una llamada que sí consumió tokens (se cobran aunque no haya texto útil)."""

    def __init__(self, message: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        super().__init__(message)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class LLMRefusalError(_BilledError):
    """El modelo se negó (stop_reason == "refusal")."""


class LLMEmptyError(_BilledError):
    """Respuesta sin texto (p. ej. `max_tokens` agotado por razonamiento)."""


class LLMUnavailableError(RuntimeError):
    """Fallaron el modelo principal y el de fallback."""

    def __init__(self, message: str, wasted_cost_usd: float = 0.0) -> None:
        super().__init__(message)
        self.wasted_cost_usd = wasted_cost_usd


@dataclass(frozen=True)
class RawCompletion:
    text: str
    input_tokens: int
    output_tokens: int


class LLMBackend(Protocol):
    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        timeout_seconds: float,
        effort: Effort,
    ) -> RawCompletion: ...


class AnthropicBackend:
    """Backend sobre `AsyncAnthropic`. Sus reintentos internos se desactivan (max_retries=0):
    los reintentos los gobierna `LLMGateway` con la política del proyecto."""

    def __init__(self, api_key: str, *, client: anthropic.AsyncAnthropic | None = None) -> None:
        self._client = client or anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        timeout_seconds: float,
        effort: Effort,
    ) -> RawCompletion:
        try:
            message = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort},
                timeout=timeout_seconds,
            )
        except anthropic.APIStatusError as exc:
            raise LLMHTTPError(exc.status_code) from exc
        except anthropic.APIConnectionError as exc:  # incluye APITimeoutError
            raise LLMTransportError(type(exc).__name__) from exc
        if message.stop_reason == "refusal":
            raise LLMRefusalError(
                "refusal", message.usage.input_tokens, message.usage.output_tokens
            )
        text = "".join(block.text for block in message.content if block.type == "text")
        if not text.strip():
            raise LLMEmptyError(
                f"sin texto (stop_reason={message.stop_reason})",
                message.usage.input_tokens,
                message.usage.output_tokens,
            )
        return RawCompletion(text, message.usage.input_tokens, message.usage.output_tokens)


class LLMCompleter(Protocol):
    """Lo que necesitan agente, planificador y juez: LLMGateway o un doble offline."""

    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]: ...


@dataclass
class _Ledger:
    wasted: float = 0.0  # costo de intentos sin texto útil (refusal / vacío)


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
    ) -> None:
        missing = [m for m in (model, fallback_model) if m and m not in prices_per_mtok]
        if missing:
            raise ValueError(f"faltan precios en llm_prices_per_mtok para: {', '.join(missing)}")
        self._backend = backend
        self._model = model
        self._fallback = fallback_model
        self._prices = prices_per_mtok
        self._max_tokens = max_tokens
        self._timeout = timeout_seconds
        self._effort = effort
        self._attempts = min(max_attempts, MAX_ATTEMPTS)
        self._fallback_attempts = min(fallback_max_attempts, MAX_ATTEMPTS)
        self._deadline = total_timeout_seconds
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
        try:
            async with asyncio.timeout(deadline):
                return await self._complete(system, user, ledger)
        except TimeoutError:
            logger.warning("llm_deadline_exceeded", extra={"deadline_s": round(deadline, 3)})
            raise LLMUnavailableError("deadline total excedido", ledger.wasted) from None

    async def _complete(self, system: str, user: str, ledger: "_Ledger") -> tuple[str, LLMUsage]:
        models = [self._model] + ([self._fallback] if self._fallback else [])
        for position, model in enumerate(models):
            attempts = self._attempts if position == 0 else self._fallback_attempts
            try:
                raw = await self._with_retries(model, system, user, attempts)
            except (LLMHTTPError, LLMTransportError, LLMRefusalError, LLMEmptyError) as exc:
                if isinstance(exc, _BilledError):
                    ledger.wasted += self.cost_usd(model, exc.input_tokens, exc.output_tokens)
                logger.warning(
                    "llm_model_failed", extra={"llm_model": model, "error_type": type(exc).__name__}
                )
                continue
            usage = LLMUsage(
                model=model,
                input_tokens=raw.input_tokens,
                output_tokens=raw.output_tokens,
                cost_usd=self.cost_usd(model, raw.input_tokens, raw.output_tokens) + ledger.wasted,
                fallback_used=position > 0,
            )
            return raw.text, usage
        raise LLMUnavailableError("modelo principal y fallback fallaron", ledger.wasted)

    async def _with_retries(
        self, model: str, system: str, user: str, attempts: int
    ) -> RawCompletion:
        attempt = 1
        while True:
            try:
                return await self._backend.complete(
                    model=model,
                    system=system,
                    user=user,
                    max_tokens=self._max_tokens,
                    timeout_seconds=self._timeout,
                    effort=self._effort,
                )
            except (LLMHTTPError, LLMTransportError) as exc:
                status = getattr(exc, "status_code", None)
                retryable = isinstance(exc, LLMTransportError) or status in RETRYABLE_STATUS
                if not retryable or attempt >= attempts:
                    raise
            await self._sleep(self._rng() * min(8.0, 0.5 * 2 ** (attempt - 1)))
            attempt += 1
