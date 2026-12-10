"""Embeddings semánticos reales: TLS (truststore), contrato HTTP, selección de proveedor y gate."""

import json
import re
import ssl
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.config import (
    EMBEDDING_SCHEMA_DIMS,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_OPENAI_BASE_URL,
    OPENAI_EMBEDDING_MODEL,
    Settings,
)
from src.evals import recall as recall_mod
from src.evals.__main__ import build_parser as suite_parser
from src.evals.dataset import EvalCase
from src.evals.recall import (
    DegradationCountingEmbedder,
    RecallReport,
    build_embedder,
    gate_passed,
    resolve_dataset,
    run_recall_eval,
)
from src.evals.semantic_dataset import (
    build_semantic_cases,
    build_semantic_documents,
    content_overlap,
)
from src.retrieval.embeddings import EmbeddingError, HashingEmbedder, HttpEmbeddingClient
from src.retrieval.search import SearchOutcome
from src.schemas.retrieval import RetrievedChunk, SearchRequest
from src.tools.http import send_with_retry

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_ENV = (
    "EMBEDDING_API_KEY",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMS",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "GEMINI_EMBEDDING_MODEL",
)


async def no_sleep(_: float) -> None:
    return None


def settings(monkeypatch: pytest.MonkeyPatch, **values: Any) -> Settings:
    for name in EMBEDDING_ENV:
        monkeypatch.delenv(name, raising=False)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


class Recorder:
    def __init__(self, statuses: list[int] | None = None, dims: int = EMBEDDING_SCHEMA_DIMS):
        self.statuses = statuses or [200]
        self.dims = dims
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        status = self.statuses[min(len(self.requests), len(self.statuses) - 1)]
        self.requests.append(request)
        if status != 200:
            return httpx.Response(status)
        n = len(json.loads(request.content)["input"])
        data = [{"index": i, "embedding": [0.01] * self.dims} for i in reversed(range(n))]
        return httpx.Response(200, json={"data": data, "model": "m"})

    def client(self, base_url: str = "https://emb.test/v1") -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self), base_url=base_url)


# ===== TLS corporativo (truststore) ==========================================================
def _fake_truststore(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    protocols: list[int] = []

    def ssl_context(protocol: int) -> ssl.SSLContext:
        protocols.append(protocol)
        return ssl.create_default_context()

    module = types.ModuleType("truststore")
    module.SSLContext = ssl_context  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "truststore", module)
    return protocols


async def test_truststore_is_used_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    protocols = _fake_truststore(monkeypatch)
    client = HttpEmbeddingClient("https://emb.test/v1", "k", "m")
    assert protocols == [ssl.PROTOCOL_TLS_CLIENT]
    assert isinstance(client.tls_verify, ssl.SSLContext)
    await client.aclose()


async def test_truststore_missing_falls_back_to_verify_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "truststore", None)  # import -> ImportError
    client = HttpEmbeddingClient("https://emb.test/v1", "k", "m")
    assert client.tls_verify is True
    await client.aclose()


async def test_truststore_disabled_uses_certifi_never_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocols = _fake_truststore(monkeypatch)
    client = HttpEmbeddingClient("https://emb.test/v1", "k", "m", use_system_truststore=False)
    assert client.tls_verify is True and protocols == []
    await client.aclose()


# ===== Contrato HTTP: dimensions=1536, orden y tamaño ========================================
async def test_sends_model_input_and_dimensions_1536() -> None:
    rec = Recorder()
    client = HttpEmbeddingClient(
        "https://emb.test/v1", "secret-key", "text-embedding-3-large", client=rec.client()
    )
    vectors = await client.embed(["hola", "adiós"])
    assert len(vectors) == 2 and all(len(v) == 1536 for v in vectors)
    [request] = rec.requests
    body = json.loads(request.content)
    assert body == {
        "model": "text-embedding-3-large",
        "input": ["hola", "adiós"],
        "dimensions": 1536,
    }
    assert request.url.path == "/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer secret-key"


async def test_gemini_openai_compatible_path_is_preserved() -> None:
    rec = Recorder()
    client = HttpEmbeddingClient(
        GEMINI_OPENAI_BASE_URL,
        "g",
        GEMINI_EMBEDDING_MODEL,
        client=rec.client(GEMINI_OPENAI_BASE_URL),
    )
    await client.embed(["x"])
    assert rec.requests[0].url.path == "/v1beta/openai/embeddings"
    assert json.loads(rec.requests[0].content)["dimensions"] == 1536


@pytest.mark.parametrize("dims", [768, 3072])
async def test_wrong_vector_size_is_rejected(dims: int) -> None:
    client = HttpEmbeddingClient(
        "https://emb.test/v1", "k", "m", client=Recorder(dims=dims).client()
    )
    with pytest.raises(EmbeddingError):
        await client.embed(["x"])


async def test_batches_preserve_order() -> None:
    rec = Recorder()
    client = HttpEmbeddingClient("https://emb.test/v1", "k", "m", batch_size=2, client=rec.client())
    assert len(await client.embed(["a", "b", "c"])) == 3
    assert [len(json.loads(r.content)["input"]) for r in rec.requests] == [2, 1]


# ===== Formas de `data[i]`: sin index (Google), desordenado, duplicado, mixto, no finito ======
def _vec(value: float, dims: int = EMBEDDING_SCHEMA_DIMS) -> list[float]:
    return [value] * dims


def _fixed_client(data: list[dict[str, Any]]) -> HttpEmbeddingClient:
    def handler(_: httpx.Request) -> httpx.Response:
        # json.dumps (allow_nan=True) emite NaN/Infinity tal como lo haría un servidor defectuoso.
        body = json.dumps({"data": data, "model": "m"})
        return httpx.Response(200, content=body, headers={"Content-Type": "application/json"})

    transport = httpx.MockTransport(handler)
    return HttpEmbeddingClient(
        "https://emb.test/v1",
        "k",
        "m",
        client=httpx.AsyncClient(transport=transport, base_url="https://emb.test/v1"),
    )


async def test_google_style_response_without_index_keeps_positional_order() -> None:
    client = _fixed_client(
        [{"object": "embedding", "embedding": _vec(0.1)}, {"embedding": _vec(0.2)}]
    )
    vectors = await client.embed(["a", "b"])
    assert [v[0] for v in vectors] == [0.1, 0.2]


async def test_unordered_indices_are_sorted() -> None:
    client = _fixed_client(
        [
            {"index": 2, "embedding": _vec(0.3)},
            {"index": 0, "embedding": _vec(0.1)},
            {"index": 1, "embedding": _vec(0.2)},
        ]
    )
    vectors = await client.embed(["a", "b", "c"])
    assert [v[0] for v in vectors] == [0.1, 0.2, 0.3]


async def test_duplicate_indices_are_rejected() -> None:
    client = _fixed_client(
        [{"index": 0, "embedding": _vec(0.1)}, {"index": 0, "embedding": _vec(0.2)}]
    )
    with pytest.raises(EmbeddingError, match="duplicado"):
        await client.embed(["a", "b"])


async def test_mixed_indices_are_rejected() -> None:
    client = _fixed_client([{"index": 0, "embedding": _vec(0.1)}, {"embedding": _vec(0.2)}])
    with pytest.raises(EmbeddingError, match="mixto"):
        await client.embed(["a", "b"])


# Google (proto3) omite `index` cuando vale 0 pero sí envía 1..N-1 en lotes.
@pytest.mark.parametrize(
    ("indices", "values"),
    [
        ([None, 1, 2], [0.1, 0.2, 0.3]),
        ([2, None, 1], [0.3, 0.1, 0.2]),
    ],
)
async def test_google_proto3_omitted_zero_index_is_ordered(
    indices: list[int | None], values: list[float]
) -> None:
    data: list[dict[str, Any]] = []
    for idx, value in zip(indices, values, strict=True):
        item: dict[str, Any] = {"object": "embedding", "embedding": _vec(value)}
        if idx is not None:
            item["index"] = idx
        data.append(item)
    vectors = await _fixed_client(data).embed(["a", "b", "c"])
    assert [v[0] for v in vectors] == [0.1, 0.2, 0.3]


@pytest.mark.parametrize(
    "indices",
    [
        [None, None, 2],  # dos ausentes: ambiguo
        [None, 0, 2],  # el ausente no puede ser 0 (ya existe) y falta el 1
        [None, 2, 3],  # falta el 1, no el 0; además 3 fuera de rango
    ],
)
async def test_corrupt_proto3_indices_are_rejected(indices: list[int | None]) -> None:
    data: list[dict[str, Any]] = []
    for pos, idx in enumerate(indices):
        item: dict[str, Any] = {"embedding": _vec(0.1 * (pos + 1))}
        if idx is not None:
            item["index"] = idx
        data.append(item)
    with pytest.raises(EmbeddingError):
        await _fixed_client(data).embed(["a", "b", "c"])


@pytest.mark.parametrize("indices", [[0, 1, 3], [1, 2, 3], [-1, 0, 1]])
async def test_full_indices_out_of_range_are_rejected(indices: list[int]) -> None:
    data = [{"index": idx, "embedding": _vec(0.1)} for idx in indices]
    with pytest.raises(EmbeddingError, match="fuera de rango"):
        await _fixed_client(data).embed(["a", "b", "c"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
async def test_non_finite_vectors_are_rejected(bad: float) -> None:
    vector = _vec(0.1)
    vector[7] = bad
    client = _fixed_client([{"index": 0, "embedding": vector}])
    with pytest.raises(EmbeddingError, match="no finitos"):
        await client.embed(["a"])


# ===== Reintentos solo transitorios, backoff con jitter y timeout ============================
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_transient_errors_are_retried_with_backoff(status: int) -> None:
    rec = Recorder([status, status, 200])
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = HttpEmbeddingClient(
        "https://emb.test/v1", "k", "m", max_attempts=3, client=rec.client(), sleep=sleep
    )
    assert len(await client.embed(["a"])) == 1
    assert len(rec.requests) == 3 and len(delays) == 2
    assert 0 <= delays[0] <= 0.5 and 0 <= delays[1] <= 1.0  # full jitter sobre 0.5 * 2^n


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("2", 2.0),  # Retry-After numérico como espera mínima
        ("0.75", 0.75),
        ("120", 8.0),  # acotado a max_delay
        ("Wed, 21 Oct 2026 07:28:00 GMT", 0.0),  # fecha HTTP: se ignora, queda el jitter
        ("-5", 0.0),  # inválido: se ignora
    ],
)
async def test_429_honors_numeric_retry_after_bounded(header: str, expected: float) -> None:
    delays: list[float] = []
    calls = 0

    async def record(delay: float) -> None:
        delays.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": header})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        response = await send_with_retry(
            http, "GET", "https://x.test", sleep=record, rng=lambda: 0.0, max_delay=8.0
        )
    assert response.status_code == 429
    assert calls == 3  # nunca más de 3 intentos aunque haya Retry-After
    assert delays == [expected, expected]


async def test_retry_after_is_ignored_for_non_429() -> None:
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, headers={"Retry-After": "5"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        await send_with_retry(http, "GET", "https://x.test", sleep=record, rng=lambda: 0.0)
    assert delays == [0.0, 0.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_non_transient_errors_are_never_retried(status: int) -> None:
    rec = Recorder([status])
    client = HttpEmbeddingClient(
        "https://emb.test/v1", "k", "m", max_attempts=3, client=rec.client(), sleep=no_sleep
    )
    with pytest.raises(httpx.HTTPStatusError):
        await client.embed(["a"])
    assert len(rec.requests) == 1


async def test_attempts_are_capped_at_three() -> None:
    rec = Recorder([503])
    client = HttpEmbeddingClient(
        "https://emb.test/v1", "k", "m", max_attempts=10, client=rec.client(), sleep=no_sleep
    )
    with pytest.raises(httpx.HTTPStatusError):
        await client.embed(["a"])
    assert len(rec.requests) == 3


async def test_explicit_timeout_is_applied_and_validated() -> None:
    client = HttpEmbeddingClient("https://emb.test/v1", "k", "m", timeout_seconds=2.5)
    assert client._client.timeout == httpx.Timeout(2.5)  # noqa: SLF001
    await client.aclose()
    with pytest.raises(ValueError):
        HttpEmbeddingClient("https://emb.test/v1", "k", "m", timeout_seconds=0)


# ===== Selección de proveedor (config) =======================================================
def test_defaults_are_openai_large_with_schema_dims(monkeypatch: pytest.MonkeyPatch) -> None:
    s = settings(monkeypatch)
    assert s.embedding_model == OPENAI_EMBEDDING_MODEL == "text-embedding-3-large"
    assert s.embedding_dims == EMBEDDING_SCHEMA_DIMS == 1536
    schema = (ROOT / "db/schema.sql").read_text(encoding="utf-8")
    assert set(re.findall(r"vector\((\d+)\)", schema)) == {"1536"}


def test_embedding_api_key_has_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings(
        monkeypatch, embedding_api_key="emb-key-123", openai_api_key="o", gemini_api_key="g"
    ).resolve_embedding_config()
    assert (cfg.provider, cfg.model, cfg.dims) == ("openai", "text-embedding-3-large", 1536)
    assert cfg.api_key.get_secret_value() == "emb-key-123"
    assert "emb-key-123" not in repr(cfg)


def test_custom_base_url_is_reported_as_custom(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings(
        monkeypatch, embedding_api_key="e", embedding_base_url="https://proxy.corp/v1"
    ).resolve_embedding_config()
    assert cfg.provider == "custom" and cfg.base_url == "https://proxy.corp/v1"


def test_openai_key_is_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings(monkeypatch, openai_api_key="o", gemini_api_key="g").resolve_embedding_config()
    assert cfg.provider == "openai" and cfg.api_key.get_secret_value() == "o"
    assert cfg.model == "text-embedding-3-large"


def test_gemini_is_selected_without_openai_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings(monkeypatch, gemini_api_key="g").resolve_embedding_config()
    assert cfg.provider == "google"
    assert cfg.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert cfg.model == GEMINI_EMBEDDING_MODEL and cfg.dims == 1536
    custom = settings(
        monkeypatch, gemini_api_key="g", gemini_embedding_model="otro-modelo"
    ).resolve_embedding_config()
    assert custom.model == "otro-modelo"


def test_no_credentials_means_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings(monkeypatch).resolve_embedding_config()
    assert cfg.provider == "none"
    with pytest.raises(EmbeddingError):
        HttpEmbeddingClient.from_config(cfg, timeout_seconds=1.0, max_attempts=2)


async def test_from_config_builds_client_with_dims(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings(monkeypatch, gemini_api_key="g").resolve_embedding_config()
    client = HttpEmbeddingClient.from_config(
        cfg, timeout_seconds=1.0, max_attempts=2, use_system_truststore=False
    )
    assert client.dims == 1536 and client.model == GEMINI_EMBEDDING_MODEL
    await client.aclose()


# ===== Gate: embeddings_degraded_count =======================================================
def test_gate_fails_when_any_embedding_degraded() -> None:
    assert gate_passed(1.0, 0.9, 0)
    assert not gate_passed(1.0, 0.9, 1)
    assert not gate_passed(0.89, 0.9, 0)


def _chunk(source: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c",
        source_id=source,
        title="t",
        chunk_index=0,
        content="x",
        language="es",
        is_monetization_sensitive=False,
        is_legal_sensitive=False,
        score=1.0,
    )


async def _run_with_fake_search(
    monkeypatch: pytest.MonkeyPatch, degraded_queries: set[str]
) -> RecallReport:
    async def fake_ingest(*_: Any, **__: Any) -> None:
        return None

    async def fake_search(
        pool: Any, embedder: Any, request: SearchRequest, **_: Any
    ) -> SearchOutcome:
        source = request.query.split("|")[1]
        return SearchOutcome(chunks=[_chunk(source)], degraded=request.query in degraded_queries)

    monkeypatch.setattr(recall_mod, "ingest_documents", fake_ingest)
    monkeypatch.setattr(recall_mod, "search_with_status", fake_search)
    cases = [EvalCase(question=f"q{i}|s{i}", expected_source_id=f"s{i}") for i in range(10)]
    return await run_recall_eval(
        None,  # type: ignore[arg-type]
        HashingEmbedder(8),
        "t",
        cases=cases,
        documents=[],
        embedder_name="real:openai:text-embedding-3-large",
        dataset_name="semantic",
    )


async def test_recall_report_fails_on_silent_bm25_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = await _run_with_fake_search(monkeypatch, {"q3|s3"})
    assert report.recall_at_k == 1.0  # BM25 "salvó" el caso...
    assert report.embeddings_degraded_count == 1
    assert report.passed is False  # ...pero la certificación semántica reprueba
    assert json.loads(report.model_dump_json())["embeddings_degraded_count"] == 1


async def test_recall_report_passes_without_degradation(monkeypatch: pytest.MonkeyPatch) -> None:
    report = await _run_with_fake_search(monkeypatch, set())
    assert report.passed and report.embeddings_degraded_count == 0
    assert report.embedder.startswith("real:") and report.dataset == "semantic"


async def test_counting_embedder_counts_failures() -> None:
    class Boom:
        dims = 8

        async def embed(self, texts: list[str]) -> list[list[float]]:
            raise httpx.ConnectError("x")

    ok = DegradationCountingEmbedder(HashingEmbedder(8))
    await ok.embed(["a"])
    assert ok.failures == 0 and ok.dims == 8
    bad = DegradationCountingEmbedder(Boom())
    with pytest.raises(httpx.ConnectError):
        await bad.embed(["a"])
    assert bad.failures == 1


# ===== Cadencia: --query-delay-seconds =======================================================
async def _run_with_delay(
    monkeypatch: pytest.MonkeyPatch, delay: float, n_cases: int = 3
) -> list[str]:
    events: list[str] = []

    async def fake_ingest(*_: Any, **__: Any) -> None:
        events.append("ingest")

    async def fake_search(
        pool: Any, embedder: Any, request: SearchRequest, **_: Any
    ) -> SearchOutcome:
        events.append(f"query:{request.query}")
        return SearchOutcome(chunks=[_chunk(request.query.split("|")[1])], degraded=False)

    async def fake_sleep(seconds: float) -> None:
        events.append(f"sleep:{seconds}")

    monkeypatch.setattr(recall_mod, "ingest_documents", fake_ingest)
    monkeypatch.setattr(recall_mod, "search_with_status", fake_search)
    cases = [EvalCase(question=f"q{i}|s{i}", expected_source_id=f"s{i}") for i in range(n_cases)]
    report = await run_recall_eval(
        None,  # type: ignore[arg-type]
        HashingEmbedder(8),
        "t",
        cases=cases,
        documents=[],
        query_delay_seconds=delay,
        sleep=fake_sleep,
    )
    assert report.hits == n_cases
    return events


async def test_query_delay_sleeps_after_ingest_and_between_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = await _run_with_delay(monkeypatch, 1.5)
    assert events == [
        "ingest",
        "sleep:1.5",
        "query:q0|s0",
        "sleep:1.5",
        "query:q1|s1",
        "sleep:1.5",
        "query:q2|s2",
    ]


async def test_zero_query_delay_never_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    events = await _run_with_delay(monkeypatch, 0.0)
    assert not any(e.startswith("sleep") for e in events)
    assert events[0] == "ingest" and len(events) == 4


async def test_negative_query_delay_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        await _run_with_delay(monkeypatch, -1.0)


def test_cli_query_delay_flag_defaults_to_zero_and_rejects_negatives() -> None:
    parser = recall_mod.build_parser()
    assert parser.parse_args([]).query_delay_seconds == 0.0
    assert parser.parse_args(["--query-delay-seconds", "2.5"]).query_delay_seconds == 2.5
    for bad in ("-1", "nan", "abc"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--query-delay-seconds", bad])


# ===== CLI: --embedder real|hashing ==========================================================
def test_cli_embedder_flag_defaults_to_hashing() -> None:
    assert recall_mod.build_parser().parse_args([]).embedder == "hashing"
    assert recall_mod.build_parser().parse_args(["--embedder", "real"]).embedder == "real"
    assert suite_parser().parse_args([]).embedder == "hashing"
    assert suite_parser().parse_args(["--embedder", "real"]).embedder == "real"
    with pytest.raises(SystemExit):
        suite_parser().parse_args(["--embedder", "otro"])


def test_dataset_auto_follows_embedder() -> None:
    assert resolve_dataset("auto", "hashing") == "synthetic"
    assert resolve_dataset("auto", "real") == "semantic"
    assert resolve_dataset("semantic", "hashing") == "semantic"


async def test_build_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder, name, close = build_embedder("hashing", settings(monkeypatch))
    assert isinstance(embedder, HashingEmbedder) and name == "hashing" and close is None
    embedder, name, close = build_embedder("real", settings(monkeypatch, gemini_api_key="g"))
    assert isinstance(embedder, HttpEmbeddingClient)
    assert name == f"real:google:{GEMINI_EMBEDDING_MODEL}"
    assert close is not None
    await close()
    with pytest.raises(SystemExit):
        build_embedder("real", settings(monkeypatch))


# ===== Dataset semántico parafraseado ========================================================
def test_semantic_dataset_has_at_least_12_paraphrased_cases() -> None:
    cases = build_semantic_cases()
    docs = {d.source_id: d for d in build_semantic_documents("t", with_distractors=False)}
    assert len(cases) >= 12
    assert len({c.question for c in cases}) == len(cases)
    for case in cases:
        assert case.expected_source_id in docs
        # Cero coincidencia de palabras de contenido con el documento esperado.
        assert content_overlap(case.question, docs[case.expected_source_id]) == set(), case


def test_semantic_corpus_includes_distractors() -> None:
    with_distractors = build_semantic_documents("t")
    alone = build_semantic_documents("t", with_distractors=False)
    assert len(with_distractors) > len(alone) >= 12
    assert len({d.source_id for d in with_distractors}) == len(with_distractors)
