"""Clientes de embeddings: HTTP (compatible con /embeddings) y determinista para tests/evals."""

import asyncio
import hashlib
import math
import re
import ssl
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from src.config import EmbeddingConfig
from src.llm.openai_compat import build_ssl_verify
from src.tools.http import MAX_ATTEMPTS, send_with_retry


class Embedder(Protocol):
    dims: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def _tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return re.findall(r"[a-z0-9]{2,}", folded)


class HashingEmbedder:
    """Embedding determinista por hashing de palabras (sin red). Para tests y evals offline."""

    def __init__(self, dims: int = 1536) -> None:
        self.dims = dims

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for token in _tokens(text):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dims
            vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector


class _EmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="ignore")  # respuesta de un tercero: campos extra normales

    index: int | None = None  # Google (/v1beta/openai/embeddings) lo omite: orden posicional
    embedding: list[float]


class _EmbeddingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: list[_EmbeddingItem]


class EmbeddingError(RuntimeError):
    pass


class HttpEmbeddingClient:
    """Cliente asíncrono para APIs compatibles con `POST {base}/embeddings` (OpenAI, Google AI).

    - `dimensions` siempre se envía (1536 = `vector(1536)` del esquema) y se valida cada vector.
    - Reintentos solo en 429/500/502/503/504 y errores de transporte, con backoff exponencial y
      full jitter (`send_with_retry`, máx. 3 intentos); timeout explícito por intento.
    - TLS: `use_system_truststore=True` usa el almacén del sistema vía `truststore` (proxies
      corporativos); si no está disponible cae a `verify=True`. Nunca `verify=False`.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        dims: int = 1536,
        timeout_seconds: float = 1.0,
        max_attempts: int = 2,
        batch_size: int = 64,
        use_system_truststore: bool = True,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds debe ser > 0")
        self.dims = dims
        self.model = model
        self._batch = batch_size
        self._max_attempts = max(1, min(max_attempts, MAX_ATTEMPTS))
        self._sleep = sleep
        self._headers = {"Authorization": f"Bearer {api_key}"}
        # Solo informativo (tests/diagnóstico): contexto TLS efectivo o `True` (certifi).
        self.tls_verify: ssl.SSLContext | bool = True
        if client is None:
            self.tls_verify = build_ssl_verify(use_system_truststore)
            client = httpx.AsyncClient(
                base_url=base_url,
                timeout=httpx.Timeout(timeout_seconds),
                verify=self.tls_verify,
            )
        self._client = client

    @classmethod
    def from_config(
        cls,
        config: EmbeddingConfig,
        *,
        timeout_seconds: float,
        max_attempts: int,
        use_system_truststore: bool = True,
    ) -> "HttpEmbeddingClient":
        if config.provider == "none":
            raise EmbeddingError("no hay proveedor de embeddings configurado")
        return cls(
            config.base_url,
            config.api_key.get_secret_value(),
            config.model,
            dims=config.dims,
            timeout_seconds=timeout_seconds,
            max_attempts=max_attempts,
            use_system_truststore=use_system_truststore,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            vectors.extend(await self._embed_batch(texts[start : start + self._batch]))
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = await send_with_retry(
            self._client,
            "POST",
            "/embeddings",  # httpx conserva el prefijo de `base_url` (p. ej. /v1beta/openai/)
            headers=self._headers,
            json={"model": self.model, "input": batch, "dimensions": self.dims},
            max_attempts=self._max_attempts,
            sleep=self._sleep,
        )
        response.raise_for_status()
        parsed = _EmbeddingResponse.model_validate(response.json())
        ordered = _order_items(parsed.data)
        if len(ordered) != len(batch) or any(len(v) != self.dims for v in ordered):
            raise EmbeddingError("respuesta de embeddings con tamaño inesperado")
        if not all(math.isfinite(x) for v in ordered for x in v):
            raise EmbeddingError("respuesta de embeddings con valores no finitos (NaN/Inf)")
        return ordered


def _order_items(items: list[_EmbeddingItem]) -> list[list[float]]:
    """Ordena los vectores según `index`, validando que sea una permutación exacta de `0..n-1`.

    - Ninguno trae `index` -> orden posicional (Google en algunas respuestas).
    - Todos lo traen -> sin duplicados y con conjunto exactamente `{0..n-1}`.
    - Proto3: el endpoint OpenAI-compatible de Google omite `index` cuando vale 0. Si
      exactamente UNO falta y el resto es exactamente `{1..n-1}`, ese elemento es el 0.
    - Cualquier otra combinación es una respuesta corrupta -> `EmbeddingError`.
    """
    n = len(items)
    indices = [item.index for item in items]
    missing = [pos for pos, idx in enumerate(indices) if idx is None]
    if len(missing) == n:
        return [item.embedding for item in items]
    present = [idx for idx in indices if idx is not None]
    if len(set(present)) != len(present):
        raise EmbeddingError("respuesta de embeddings con `index` duplicado")
    if not missing:
        if set(present) != set(range(n)):
            raise EmbeddingError("respuesta de embeddings con `index` fuera de rango")
        resolved = present
    elif len(missing) == 1 and set(present) == set(range(1, n)):
        resolved = [0 if idx is None else idx for idx in indices]  # cero omitido (proto3)
    else:
        raise EmbeddingError("respuesta de embeddings con `index` mixto (presente y ausente)")
    by_index = dict(zip(resolved, (item.embedding for item in items), strict=True))
    return [by_index[i] for i in range(n)]
