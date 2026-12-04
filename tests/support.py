"""Entorno de integración de la Fase 2: orquestador + HITL + webhook sobre Postgres/Redis reales."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from src.agents.conversation import MessageProcessor
from src.agents.orchestrator import AgentOrchestrator
from src.agents.rag import RagAgent
from src.agents.router import RuleRouter
from src.agents.tool_loop import Planner
from src.api.webhook import Container, compute_signature
from src.config import Settings
from src.main import create_app
from src.memory.hitl import PendingActionStore
from src.memory.session import SessionStore
from src.retrieval.embeddings import Embedder, HashingEmbedder
from src.retrieval.ingest import ingest_document
from src.retrieval.rerank import Reranker
from src.schemas.retrieval import DocumentInput
from src.tools.agent_tools import ToolExecutor
from src.tools.crm import LeadProfile, StubCRMClient
from src.tools.whatsapp import StubWhatsAppSender
from tests.test_rag import FakeGateway, reply

SECRET = "app-secret"
USER = "5215512345678"


@dataclass
class AgentEnv:
    client: httpx.AsyncClient
    tenant: str
    gateway: FakeGateway
    crm: StubCRMClient
    sender: StubWhatsAppSender
    hitl: PendingActionStore
    executor: ToolExecutor
    orchestrator: AgentOrchestrator
    sessions: SessionStore
    container: Container
    pool: AsyncConnectionPool[Any]
    redis: Redis
    prefix: str


def wa_payload(text: str, msg_id: str, phone_id: str = "111", user: str = USER) -> dict[str, Any]:
    message = {"from": user, "id": msg_id, "timestamp": "1", "type": "text", "text": {"body": text}}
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
                            "messages": [message],
                        },
                    }
                ],
            }
        ],
    }


async def send(env: AgentEnv, text: str, msg_id: str, *, user: str = USER) -> httpx.Response:
    raw = json.dumps(wa_payload(text, msg_id, user=user)).encode()
    response = await env.client.post(
        "/webhook",
        content=raw,
        headers={"X-Hub-Signature-256": compute_signature(SECRET, raw)},
    )
    await env.container.runner.drain()
    return response


async def build_env(
    pool: AsyncConnectionPool[Any],
    redis: Redis,
    prefix: str,
    client_factory: Any,
    *,
    gateway: FakeGateway | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    max_steps: int = 5,
    agentic: bool = False,
    rule_planner: Planner | None = None,
    hitl_ttl: int = 120,
    crm: StubCRMClient | None = None,
    tool_timeout: float = 5.0,
) -> AgentEnv:
    tenant = f"{prefix}_a"
    search_embedder = embedder or HashingEmbedder()
    # La ingesta siempre usa el embedder determinista (el de búsqueda puede estar degradado).
    for source, text in [
        ("refund", "Aceptamos devoluciones del pedido dentro de 30 días con factura."),
        ("hours", "La tienda en línea funciona todos los días."),
    ]:
        await ingest_document(
            pool,
            HashingEmbedder(),
            DocumentInput(tenant_id=tenant, source_id=source, title=source, text=text),
        )
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        whatsapp_app_secret=SECRET,
        whatsapp_verify_token="verify",
        tenant_by_phone_number_id={"111": tenant},
        rate_limit_user_per_minute=50,
        max_message_chars=300,
    )
    gateway = gateway or FakeGateway(reply())
    crm = crm or StubCRMClient(
        {USER: LeadProfile(phone=USER, nombre="Ana", numero_de_pedido="A-1234")}
    )
    hitl = PendingActionStore(redis, prefix=prefix, ttl_seconds=hitl_ttl)
    sessions = SessionStore(redis, prefix=prefix)
    executor = ToolExecutor(
        pool=pool,
        embedder=search_embedder,
        crm=crm,
        hitl=hitl,
        reranker=reranker,
        timeout_seconds=tool_timeout,
        clock=lambda: datetime(2026, 12, 7, 16, 0, tzinfo=UTC),  # lunes 10:00 en CDMX
    )
    rag = RagAgent(
        pool,
        search_embedder,
        gateway,  # type: ignore[arg-type]
        allowed_domains=frozenset({"empresa.com"}),
        reranker=reranker,
    )
    orchestrator = AgentOrchestrator(
        rag,
        RuleRouter(agentic_enabled=agentic),
        executor,
        hitl,
        max_tool_steps=max_steps,
        hitl_ttl_seconds=hitl_ttl,
        rule_planner=rule_planner,
    )
    sender = StubWhatsAppSender()
    processor = MessageProcessor(orchestrator, sessions, sender, crm, max_chars=300)
    container = Container(settings=settings, processor=processor)
    app = create_app(container)
    client = client_factory(app)
    return AgentEnv(
        client, tenant, gateway, crm, sender, hitl, executor, orchestrator, sessions,
        container, pool, redis, prefix,
    )  # fmt: skip
