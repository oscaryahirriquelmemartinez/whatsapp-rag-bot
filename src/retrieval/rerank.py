"""Hook asíncrono de reranking: no-op por defecto, local determinista o Cohere Rerank v3."""

import asyncio
import math
import ssl
from collections.abc import Awaitable, Callable
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from src.llm.openai_compat import build_ssl_verify
from src.observability.logging import get_logger, mask_pii
from src.retrieval.embeddings import _tokens
from src.schemas.retrieval import RetrievedChunk
from src.tools.http import send_with_retry

logger = get_logger("whatsapp_rag_bot.rerank")


class Reranker(Protocol):
    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]: ...


class NoopReranker:
    """Conserva el orden de RRF."""

    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        return chunks[:top_k]


class LocalOverlapReranker:
    """Determinista y offline: prioriza fragmentos que cubren más términos de la consulta."""

    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        query_terms = set(_tokens(query))
        if not query_terms:
            return chunks[:top_k]
        scored: list[tuple[float, int, RetrievedChunk]] = []
        for position, chunk in enumerate(chunks):
            terms = set(_tokens(chunk.content)) | set(_tokens(chunk.title))
            coverage = len(query_terms & terms) / len(query_terms)
            density = len(query_terms & terms) / math.sqrt(len(terms) or 1)
            scored.append((coverage + 0.1 * density, position, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))  # estable: empate -> orden RRF
        return [
            chunk.model_copy(update={"rerank_score": round(score, 6)})
            for score, _, chunk in scored[:top_k]
        ]


class _CohereItem(BaseModel):
    model_config = ConfigDict(extra="ignore")  # respuesta de un tercero

    index: int
    relevance_score: float


class _CohereResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    results: list[_CohereItem]


class CohereReranker:
    """Cohere Rerank v3 con timeout corto. Ante cualquier fallo conserva el orden de RRF."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "rerank-multilingual-v3.0",
        base_url: str = "https://api.cohere.com",
        timeout_seconds: float = 1.5,
        use_system_truststore: bool = True,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._sleep = sleep
        # Solo informativo (tests/diagnóstico): contexto TLS efectivo o `True` (certifi).
        self.tls_verify: ssl.SSLContext | bool = True
        if client is None:
            # Almacén del sistema vía `truststore`; sin él, `verify=True`. Nunca `verify=False`.
            self.tls_verify = build_ssl_verify(use_system_truststore)
            client = httpx.AsyncClient(
                base_url=base_url,
                timeout=httpx.Timeout(timeout_seconds),
                verify=self.tls_verify,
            )
        self._client = client

    async def aclose(self) -> None:
        await self._client.aclose()

    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if len(chunks) <= 1:
            return chunks[:top_k]
        try:
            response = await send_with_retry(
                self._client,
                "POST",
                "/v2/rerank",
                headers=self._headers,
                json={
                    "model": self._model,
                    "query": mask_pii(query),
                    "documents": [c.content for c in chunks],
                    "top_n": min(top_k, len(chunks)),
                },
                max_attempts=2,
                sleep=self._sleep,
            )
            response.raise_for_status()
            parsed = _CohereResponse.model_validate(response.json())
            ranked = [
                chunks[item.index].model_copy(update={"rerank_score": item.relevance_score})
                for item in parsed.results
                if 0 <= item.index < len(chunks)
            ]
        except (httpx.HTTPError, ValidationError, ValueError) as exc:
            logger.warning("rerank_failed", extra={"error_type": type(exc).__name__})
            return chunks[:top_k]
        return ranked[:top_k] if ranked else chunks[:top_k]
