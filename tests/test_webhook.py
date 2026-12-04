import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
import pytest_asyncio
from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from src.agents.conversation import MessageProcessor
from src.agents.rag import RagAgent
from src.api.webhook import Container, compute_signature
from src.config import Settings
from src.main import create_app
from src.memory.session import SessionStore
from src.retrieval.embeddings import HashingEmbedder
from src.retrieval.ingest import ingest_document
from src.schemas.retrieval import DocumentInput
from src.tools.crm import LeadProfile, StubCRMClient
from src.tools.whatsapp import HttpWhatsAppSender, StubWhatsAppSender
from tests.test_rag import FakeGateway, reply

pytestmark = pytest.mark.integration

SECRET = "app-secret"
USER = "5215512345678"


@dataclass
class Env:
    client: httpx.AsyncClient
    sender: StubWhatsAppSender
    crm: StubCRMClient
    gateway: FakeGateway
    sessions: SessionStore
    tenant: str
    container: Container


def payload(
    text: str = "¿Puedo devolver mi pedido?",
    msg_id: str = "wamid.1",
    phone_id: str = "111",
    kind: str = "text",
) -> dict[str, Any]:
    message: dict[str, Any] = {"from": USER, "id": msg_id, "timestamp": "1", "type": kind}
    if kind == "text":
        message["text"] = {"body": text}
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "1",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messaging_product": "whatsapp",
                            "metadata": {"display_phone_number": "1", "phone_number_id": phone_id},
                            "contacts": [{"profile": {"name": "Ana"}, "wa_id": USER}],
                            "messages": [message],
                        },
                    }
                ],
            }
        ],
    }


async def post(
    env: Env, body: dict[str, Any] | bytes, *, secret: str | None = SECRET, **headers: str
) -> httpx.Response:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    if secret is not None:
        headers["X-Hub-Signature-256"] = compute_signature(secret, raw)
    response = await env.client.post("/webhook", content=raw, headers=headers)
    await env.container.runner.drain()  # el procesamiento corre en segundo plano
    return response


@pytest_asyncio.fixture
async def env(pool: AsyncConnectionPool[Any], redis: Redis, prefix: str) -> AsyncIterator[Env]:
    tenant = f"{prefix}_a"
    embedder = HashingEmbedder()
    await ingest_document(
        pool,
        embedder,
        DocumentInput(
            tenant_id=tenant,
            source_id="refund",
            title="Reembolsos",
            text="Aceptamos devoluciones del pedido dentro de 30 días.",
        ),
    )
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        whatsapp_app_secret=SECRET,
        whatsapp_verify_token="verify-me",
        tenant_by_phone_number_id={"111": tenant},
        rate_limit_user_per_minute=3,
        max_message_chars=200,
        webhook_max_body_bytes=4096,
    )
    sessions = SessionStore(redis, prefix=prefix, history_max_messages=6)
    gateway = FakeGateway(reply())
    sender = StubWhatsAppSender()
    crm = StubCRMClient({USER: LeadProfile(phone=USER, nombre="Ana", correo="ana@example.com")})
    processor = MessageProcessor(
        RagAgent(pool, embedder, gateway, allowed_domains=frozenset({"empresa.com"})),  # type: ignore[arg-type]
        sessions,
        sender,
        crm,
        user_limit=settings.rate_limit_user_per_minute,
        tenant_limit=settings.rate_limit_tenant_per_minute,
        max_chars=settings.max_message_chars,
    )
    container = Container(settings=settings, processor=processor)
    app = create_app(container)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield Env(client, sender, crm, gateway, sessions, tenant, container)


# --- frontera: firma, tamaño, esquema -------------------------------------------------------
@pytest.mark.parametrize("secret", [None, "wrong-secret"])
async def test_invalid_or_missing_signature_rejected(env: Env, secret: str | None) -> None:
    response = await post(env, payload(), secret=secret)
    assert response.status_code == 401
    assert env.sender.sent == [] and env.gateway.prompts == []


async def test_tampered_body_rejected(env: Env) -> None:
    raw = json.dumps(payload()).encode()
    response = await env.client.post(
        "/webhook",
        content=raw.replace(b"devolver", b"DEVOLVER"),
        headers={"X-Hub-Signature-256": compute_signature(SECRET, raw)},
    )
    assert response.status_code == 401


async def test_oversized_payload_blocked_by_content_length_and_stream(env: Env) -> None:
    big = payload(text="x" * 10_000)
    response = await post(env, big)
    assert response.status_code == 413 and env.gateway.prompts == []

    async def chunks() -> AsyncIterator[bytes]:  # sin Content-Length (chunked)
        for _ in range(10):
            yield b"x" * 1024

    streamed = await env.client.post("/webhook", content=chunks())
    assert streamed.status_code == 413


async def test_invalid_payload_with_valid_signature_is_400(env: Env) -> None:
    assert (await post(env, b"not json")).status_code == 400
    assert (await post(env, {"entry": "x"})).status_code == 400


async def test_verification_handshake(env: Env) -> None:
    ok = await env.client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "verify-me", "hub.challenge": "1234"},
    )
    assert ok.status_code == 200 and ok.text == "1234"
    bad = await env.client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "1"},
    )
    assert bad.status_code == 403
    assert (await env.client.get("/webhook")).status_code == 403


async def test_webhook_disabled_without_container() -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        assert (await client.post("/webhook", content=b"{}")).status_code == 503


# --- flujo end-to-end -----------------------------------------------------------------------
async def test_end_to_end_answer_sets_history_and_request_id(env: Env) -> None:
    response = await post(env, payload(), **{"X-Request-ID": "req-123"})
    assert response.status_code == 200
    assert response.json() == {"status": "accepted", "messages": 1}
    assert response.headers["X-Request-ID"] == "req-123"
    assert env.sender.sent == [("111", USER, "Puedes devolverlo en 30 días.")]
    history = await env.sessions.get_history(env.tenant, USER)
    assert [m.role for m in history] == ["user", "assistant"]


async def test_duplicate_message_id_is_processed_once(env: Env) -> None:
    for _ in range(3):
        assert (await post(env, payload(msg_id="wamid.dup"))).status_code == 200
    assert len(env.gateway.prompts) == 1 and len(env.sender.sent) == 1


async def test_rate_limit_blocks_after_user_limit(env: Env) -> None:
    for i in range(5):
        await post(env, payload(msg_id=f"wamid.{i}"))
    assert len(env.sender.sent) == 3 and len(env.gateway.prompts) == 3


async def test_too_long_message_is_rejected_without_llm(env: Env) -> None:
    await post(env, payload(text="a" * 300))
    assert len(env.sender.sent) == 1 and "demasiado largo" in env.sender.sent[0][2]
    assert env.gateway.prompts == []


async def test_unknown_phone_number_and_non_text_are_ignored(env: Env) -> None:
    assert (await post(env, payload(phone_id="999"))).json()["messages"] == 0
    assert (await post(env, payload(kind="image", msg_id="wamid.img"))).json()["messages"] == 0
    assert env.sender.sent == [] and env.gateway.prompts == []


async def test_control_characters_are_stripped(env: Env) -> None:
    await post(env, payload(text="devolver\x00 pedido‮"))
    assert "\x00" not in env.gateway.prompts[0] and "‮" not in env.gateway.prompts[0]


async def test_handoff_creates_ticket_prefilled_from_crm(env: Env) -> None:
    env.gateway.replies = [reply(confidence=0.3)]
    await post(env, payload(msg_id="wamid.h"))
    [ticket] = env.crm.tickets
    assert ticket.handoff.nombre == "Ana" and ticket.handoff.correo == "ana@example.com"
    assert "numero_de_pedido" in ticket.handoff.missing_fields
    assert ticket.idempotency_key == f"{env.tenant}:wamid.h"
    assert "TCK-0001" in env.sender.sent[0][2]


async def test_failure_before_reply_releases_claim_so_retry_works(env: Env) -> None:
    env.gateway.replies = [RuntimeError("boom"), reply()]
    first = await post(env, payload(msg_id="wamid.retry"))
    assert first.status_code == 200 and env.sender.sent == []  # error interno: sin respuesta
    await post(env, payload(msg_id="wamid.retry"))  # el reintento del webhook sí procesa
    assert len(env.sender.sent) == 1


async def test_logs_are_structured_without_pii(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    await post(
        env, payload(text="escríbeme a ana@example.com o al +52 55 1234 5678 sobre mi pedido")
    )
    [record] = [r for r in caplog.records if r.message == "message_processed"]
    assert record.tenant_id == env.tenant and record.outcome == "replied"  # type: ignore[attr-defined]
    assert record.request_id  # type: ignore[attr-defined]
    assert {"retrieval", "llm", "total"} <= set(record.timings_ms)  # type: ignore[attr-defined]
    dump = json.dumps({r.getMessage(): str(r.__dict__) for r in caplog.records})
    assert USER not in dump and "ana@example.com" not in dump and "5678" not in dump


# --- envío saliente: reintentos ante 429/503 ------------------------------------------------
@pytest.mark.parametrize("status", [429, 503])
async def test_whatsapp_sender_retries_then_succeeds(status: int) -> None:
    seen: list[httpx.Request] = []

    async def no_sleep(_: float) -> None:
        return None

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200 if len(seen) == 3 else status, json={})

    http = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://graph.test/v1"
    )
    sender = HttpWhatsAppSender("https://graph.test/v1", "tok", client=http, sleep=no_sleep)
    await sender.send_text("111", USER, "hola")
    assert len(seen) == 3 and seen[0].headers["Authorization"] == "Bearer tok"
    assert json.loads(seen[0].content)["to"] == USER
    await sender.aclose()
