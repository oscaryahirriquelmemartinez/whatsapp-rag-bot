"""Reintentos HTTP compartidos: backoff exponencial con full jitter, máx. 3 intentos."""

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3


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
    """
    attempts = min(max_attempts, MAX_ATTEMPTS)
    attempt = 1
    while True:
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
        await sleep(rng() * min(max_delay, base_delay * 2 ** (attempt - 1)))
        attempt += 1
