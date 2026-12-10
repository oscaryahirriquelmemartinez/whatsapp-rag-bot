"""Reintentos HTTP compartidos: backoff exponencial con full jitter, máx. 3 intentos."""

import asyncio
import math
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Lee `Retry-After` numérico (segundos). Formato fecha HTTP o valores inválidos -> None."""
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


async def send_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
    **kwargs: Any,
) -> httpx.Response:
    """Reintenta HTTP 429/500/502/503/504 y errores de transporte (máx. 3 intentos totales).

    Backoff exponencial con full jitter. 400/401/403/404 y demás 4xx nunca se reintentan.
    En 429 con `Retry-After` numérico, ese valor actúa como espera mínima, siempre acotada
    a `max_delay` (no añade intentos ni rompe el tope de 3).
    """
    attempts = min(max_attempts, MAX_ATTEMPTS)
    attempt = 1
    while True:
        retry_after: float | None = None
        try:
            response = await client.request(method, url, **kwargs)
        except httpx.UnsupportedProtocol:
            raise
        except httpx.TransportError:
            if attempt >= attempts:
                raise
        else:
            if response.status_code not in RETRYABLE_STATUS or attempt >= attempts:
                return response
            if response.status_code == 429:
                retry_after = _retry_after_seconds(response)
        delay = rng() * min(max_delay, base_delay * 2 ** (attempt - 1))
        if retry_after is not None:
            delay = min(max_delay, max(delay, retry_after))
        await sleep(delay)
        attempt += 1
