import httpx
import pytest
from pydantic import ValidationError

from src.retrieval.chunking import chunk_text
from src.retrieval.embeddings import EmbeddingError, HashingEmbedder, HttpEmbeddingClient
from src.retrieval.search import lexical_query, rrf_fuse
from src.schemas.retrieval import SearchRequest


async def no_sleep(_: float) -> None:
    return None


def test_chunking_is_deterministic_and_bounded() -> None:
    text = "\n\n".join(f"Párrafo {i}. " + "palabra " * 60 for i in range(12))
    first = chunk_text(text, max_chars=400, overlap=60)
    assert first == chunk_text(text, max_chars=400, overlap=60)
    assert len(first) > 3
    assert all(len(c) <= 400 for c in first)
    assert all(c.strip() for c in first)


def test_chunking_splits_giant_unit_and_keeps_all_words() -> None:
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, max_chars=100, overlap=0)
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_chunking_overlap_carries_context() -> None:
    text = "\n\n".join(f"Sección {i} " + "x" * 150 for i in range(3))
    chunks = chunk_text(text, max_chars=400, overlap=60)
    assert len(chunks) >= 2


def test_chunking_validates_params() -> None:
    with pytest.raises(ValueError):
        chunk_text("hola", max_chars=10)
    with pytest.raises(ValueError):
        chunk_text("hola" * 50, max_chars=100, overlap=80)
    assert chunk_text("   \n\n  ") == []


def test_rrf_fuse_prefers_items_ranked_by_both_lists() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["c", "b", "d"]], k=60)
    ids = [item for item, _ in fused]
    # b y c aparecen en ambas listas; a y d solo en una.
    assert set(ids[:2]) == {"b", "c"} and ids[2:] == ["a", "d"]
    assert fused == rrf_fuse([["a", "b", "c"], ["c", "b", "d"]], k=60)
    scores = dict(fused)
    assert scores["b"] == pytest.approx(2 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)


def test_lexical_query_is_safe() -> None:
    assert lexical_query("¿Cuáles son los plazos?") == "cuáles | son | los | plazos"
    query = lexical_query("a'; DROP TABLE x; -- & | ! ( ) :*")
    assert query is not None and not any(ch in query.replace(" | ", "") for ch in "'&!():*;")
    assert lexical_query("? ! .") is None


def test_search_request_requires_tenant() -> None:
    with pytest.raises(ValidationError):
        SearchRequest.model_validate({"query": "hola"})
    with pytest.raises(ValidationError):
        SearchRequest(tenant_id="  ", query="hola")
    with pytest.raises(ValidationError):
        SearchRequest.model_validate({"tenant_id": "t", "query": "hola", "extra": 1})


async def test_hashing_embedder_is_deterministic_unit_vectors() -> None:
    embedder = HashingEmbedder()
    [a, b] = await embedder.embed(["Facturación de envíos", "facturacion de envios"])
    assert len(a) == 1536 and a == b
    assert sum(v * v for v in a) == pytest.approx(1.0)


def _embedding_transport(
    statuses: list[int], dims: int = 8
) -> tuple[list[int], httpx.MockTransport]:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = statuses[min(len(seen), len(statuses) - 1)]
        seen.append(status)
        if status != 200:
            return httpx.Response(status)
        n = len(__import__("json").loads(request.content)["input"])
        data = [{"index": i, "embedding": [0.1] * dims, "object": "embedding"} for i in range(n)]
        return httpx.Response(200, json={"data": data, "model": "m", "usage": {}})

    return seen, httpx.MockTransport(handler)


@pytest.mark.parametrize("status", [429, 503])
async def test_embedding_client_retries_then_succeeds(status: int) -> None:
    seen, transport = _embedding_transport([status, status, 200])
    http = httpx.AsyncClient(transport=transport, base_url="https://emb.test")
    client = HttpEmbeddingClient(
        "https://emb.test", "k", "m", dims=8, client=http, sleep=no_sleep, max_attempts=3
    )
    assert len(await client.embed(["a", "b"])) == 2
    assert seen == [status, status, 200]
    await client.aclose()


async def test_embedding_client_default_budget_is_two_attempts_and_never_retries_400() -> None:
    seen, transport = _embedding_transport([503])
    http = httpx.AsyncClient(transport=transport, base_url="https://emb.test")
    client = HttpEmbeddingClient("https://emb.test", "k", "m", dims=8, client=http, sleep=no_sleep)
    with pytest.raises(httpx.HTTPStatusError):
        await client.embed(["a"])
    assert len(seen) == 2  # presupuesto de latencia: 2 intentos por defecto

    seen400, transport400 = _embedding_transport([400])
    client400 = HttpEmbeddingClient(
        "https://emb.test",
        "k",
        "m",
        dims=8,
        client=httpx.AsyncClient(transport=transport400, base_url="https://emb.test"),
        sleep=no_sleep,
    )
    with pytest.raises(httpx.HTTPStatusError):
        await client400.embed(["a"])
    assert seen400 == [400]


async def test_embedding_client_rejects_wrong_dimensions() -> None:
    _, transport = _embedding_transport([200], dims=4)
    http = httpx.AsyncClient(transport=transport, base_url="https://emb.test")
    client = HttpEmbeddingClient("https://emb.test", "k", "m", dims=8, client=http, sleep=no_sleep)
    with pytest.raises(EmbeddingError):
        await client.embed(["a"])
