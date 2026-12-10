"""RRF ponderado (k=10), contexto de título en embeddings, ingesta en bloque y TLS de Cohere."""

import ssl
import sys
import types
from typing import Any

import pytest
from psycopg_pool import AsyncConnectionPool

from src.config import Settings
from src.retrieval.embeddings import HashingEmbedder
from src.retrieval.ingest import embedding_inputs, ingest_documents
from src.retrieval.rerank import CohereReranker
from src.retrieval.search import hybrid_search, rrf_fuse
from src.schemas.retrieval import DocumentInput, SearchRequest

K, WEIGHTS = 10, (1.0, 0.75)


def ranking(positions: dict[str, int], filler: str) -> list[str]:
    """Lista ordenada donde cada id ocupa exactamente su posición (1-based); resto relleno."""
    size = max(positions.values(), default=0)
    slots = [f"{filler}{i}" for i in range(1, size + 1)]
    for item, rank in positions.items():
        slots[rank - 1] = item
    return slots


def fused_scores(vec: dict[str, int], lex: dict[str, int]) -> dict[str, float]:
    return dict(rrf_fuse([ranking(vec, "v"), ranking(lex, "l")], k=K, weights=WEIGHTS))


def test_rrf_without_weights_is_classic_rrf() -> None:
    rankings = [["a", "b", "c"], ["c", "b", "d"]]
    assert rrf_fuse(rankings, k=60) == rrf_fuse(rankings, k=60, weights=(1.0, 1.0))


def test_rrf_weights_must_match_rankings_and_be_positive() -> None:
    with pytest.raises(ValueError):
        rrf_fuse([["a"], ["b"]], weights=(1.0,))
    with pytest.raises(ValueError):
        rrf_fuse([["a"], ["b"]], weights=(1.0, 0.0))


def test_semantic_top1_beats_distractors_present_in_both_lists() -> None:
    scores = fused_scores({"hit": 1, "d10": 10, "d20": 20}, {"d10": 10, "d20": 20})
    assert scores["hit"] == pytest.approx(1.0 / 11)
    assert scores["d10"] == pytest.approx(1.0 / 20 + 0.75 / 20)
    assert scores["d20"] == pytest.approx(1.0 / 30 + 0.75 / 30)
    assert scores["hit"] > scores["d10"] > scores["d20"]


def test_exact_lexical_top1_beats_vector_rank5_and_enters_top5() -> None:
    scores = fused_scores({"v1": 1, "v2": 2, "v3": 3, "v4": 4, "v5": 5}, {"exact": 1})
    assert scores["exact"] == pytest.approx(0.75 / 11)
    assert scores["v5"] == pytest.approx(1.0 / 15)
    assert scores["exact"] > scores["v5"]
    top5 = [item for item, _ in sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:5]]
    assert "exact" in top5 and "v5" not in top5


def test_settings_defaults_for_weighted_rrf(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RRF_K", "RRF_VECTOR_WEIGHT", "RRF_LEXICAL_WEIGHT"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (settings.rrf_k, settings.rrf_vector_weight, settings.rrf_lexical_weight) == (
        10,
        1.0,
        0.75,
    )
    with pytest.raises(ValueError):
        Settings(_env_file=None, rrf_lexical_weight=0)  # type: ignore[call-arg]


def _doc(title: str, source: str = "s1", tenant: str = "t") -> DocumentInput:
    return DocumentInput(tenant_id=tenant, source_id=source, title=title, text="Texto del chunk.")


def test_embedding_inputs_prefix_title_only_when_present() -> None:
    assert embedding_inputs(_doc("Envíos"), ["uno", "dos"]) == ["Envíos\n\nuno", "Envíos\n\ndos"]
    assert embedding_inputs(_doc("   "), ["uno"]) == ["uno"]


class RecordingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.batches: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return await super().embed(texts)


@pytest.mark.integration
async def test_ingest_documents_embeds_in_one_call_and_keeps_raw_content(
    pool: AsyncConnectionPool[Any], prefix: str
) -> None:
    tenant = f"{prefix}_batch"
    docs = [_doc(f"Título {i}", source=f"s{i}", tenant=tenant) for i in range(3)]
    embedder = RecordingEmbedder()
    results = await ingest_documents(pool, embedder, docs)
    assert [r.status for r in results] == ["created"] * 3
    assert embedder.batches == [[f"Título {i}\n\nTexto del chunk." for i in range(3)]]
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT DISTINCT content FROM chunks WHERE tenant_id = %s", (tenant,)
        )
        assert [row[0] for row in await cur.fetchall()] == ["Texto del chunk."]

    again = await ingest_documents(pool, embedder, docs)  # sin cambios: cero llamadas
    assert [r.status for r in again] == ["unchanged"] * 3 and len(embedder.batches) == 1
    found = await hybrid_search(
        pool, embedder, SearchRequest(tenant_id=tenant, query="Texto del chunk")
    )
    assert {c.source_id for c in found} == {"s0", "s1", "s2"}


def _fake_truststore(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    protocols: list[int] = []

    def ssl_context(protocol: int) -> ssl.SSLContext:
        protocols.append(protocol)
        return ssl.create_default_context()

    module = types.ModuleType("truststore")
    module.SSLContext = ssl_context  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "truststore", module)
    return protocols


async def test_cohere_uses_system_truststore_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    protocols = _fake_truststore(monkeypatch)
    reranker = CohereReranker("k")
    assert protocols == [ssl.PROTOCOL_TLS_CLIENT]
    assert isinstance(reranker.tls_verify, ssl.SSLContext)
    await reranker.aclose()


async def test_cohere_without_truststore_falls_back_to_verify_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "truststore", None)  # import -> ImportError
    reranker = CohereReranker("k")
    assert reranker.tls_verify is True
    await reranker.aclose()
    _fake_truststore(monkeypatch)
    disabled = CohereReranker("k", use_system_truststore=False)
    assert disabled.tls_verify is True  # nunca verify=False
    await disabled.aclose()


@pytest.mark.integration
async def test_exact_spanish_term_is_lexical_top1_not_flattened_by_english_config(
    pool: AsyncConnectionPool[Any], prefix: str
) -> None:
    tenant = f"{prefix}_lex"
    docs = [
        DocumentInput(
            tenant_id=tenant,
            source_id=source,
            title="FAQ",
            text=f"Información oficial sobre el {aspect} de comisiones. Aplica en todas partes.",
        )
        for source, aspect in [("costo", "costo"), ("plazo", "plazo"), ("cancel", "cancelación")]
    ]
    await ingest_documents(pool, HashingEmbedder(), docs)
    query = "Quiero información sobre cancelaciones en comisiones"
    for _ in range(3):  # determinista: no depende del desempate por UUID
        found = await hybrid_search(
            pool, HashingEmbedder(), SearchRequest(tenant_id=tenant, query=query)
        )
        best_lexical = min(found, key=lambda c: c.lexical_rank or 99)
        assert best_lexical.source_id == "cancel" and best_lexical.lexical_rank == 1
