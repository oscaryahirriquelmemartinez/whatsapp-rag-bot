"""Clientes de embeddings: HTTP (compatible con /embeddings) y determinista para tests/evals."""

import asyncio
import hashlib
import math
import re
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from src.tools.http import send_with_retry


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

    index: int
    embedding: list[float]


class _EmbeddingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: list[_EmbeddingItem]


class EmbeddingError(RuntimeError):
    pass


class HttpEmbeddingClient:
    """Cliente asíncrono para APIs compatibles con `POST {base}/embeddings`."""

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
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.dims = dims
        self._model = model
        self._batch = batch_size
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(timeout_seconds)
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
            "/embeddings",
            headers=self._headers,
            json={"model": self._model, "input": batch, "dimensions": self.dims},
            max_attempts=self._max_attempts,
            sleep=self._sleep,
        )
        response.raise_for_status()
        parsed = _EmbeddingResponse.model_validate(response.json())
        ordered = [item.embedding for item in sorted(parsed.data, key=lambda i: i.index)]
        if len(ordered) != len(batch) or any(len(v) != self.dims for v in ordered):
            raise EmbeddingError("respuesta de embeddings con tamaño inesperado")
        return ordered
