"""Construcción de las dependencias reales de producción/desarrollo."""

import asyncio
import inspect
from contextlib import AsyncExitStack

from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from src.agents.budget import BudgetTracker
from src.agents.conversation import MessageProcessor
from src.agents.orchestrator import AgentOrchestrator
from src.agents.rag import RagAgent
from src.agents.router import RuleRouter
from src.agents.tool_loop import LLMPlanner
from src.api.runner import BackgroundRunner
from src.api.webhook import Container
from src.config import Settings
from src.llm.factory import build_gateway
from src.memory.hitl import PendingActionStore
from src.memory.session import SessionStore
from src.retrieval.embeddings import HttpEmbeddingClient
from src.retrieval.rerank import CohereReranker, LocalOverlapReranker, Reranker
from src.tools.agent_tools import ToolExecutor
from src.tools.crm import (
    CRMClient,
    HttpCRMClient,
    SignedWebhookAlertClient,
    StubCRMClient,
)
from src.tools.whatsapp import HttpWhatsAppSender


def is_configured(settings: Settings) -> bool:
    return all(
        [
            settings.database_url,
            settings.redis_url,
            not settings.missing_llm_settings(),
            settings.resolve_embedding_config().provider != "none",
            settings.whatsapp_app_secret.get_secret_value(),
            settings.whatsapp_access_token.get_secret_value(),
        ]
    )


async def build_container(settings: Settings, stack: AsyncExitStack) -> Container:
    """Abre pool, Redis y clientes HTTP; `stack` los cierra en orden inverso al apagar."""
    pool: AsyncConnectionPool = AsyncConnectionPool(settings.database_url, open=False)
    await pool.open(wait=True, timeout=10)
    stack.push_async_callback(pool.close)

    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    stack.push_async_callback(redis.aclose)

    # OpenAI (EMBEDDING_API_KEY / OPENAI_API_KEY) o Google AI (GEMINI_API_KEY), 1536 dims.
    embedder = HttpEmbeddingClient.from_config(
        settings.resolve_embedding_config(),
        timeout_seconds=settings.embedding_timeout_seconds,
        max_attempts=settings.embedding_max_attempts,
        use_system_truststore=settings.embedding_use_system_truststore,
    )
    stack.push_async_callback(embedder.aclose)

    sessions = SessionStore(
        redis,
        idempotency_ttl=settings.idempotency_ttl_seconds,
        in_progress_ttl=settings.in_progress_ttl_seconds,
        history_ttl=settings.history_ttl_seconds,
        history_max_messages=settings.history_max_messages,
    )
    # Proveedor primario/respaldo según LLM_PROVIDER / LLM_FALLBACK_PROVIDER; los clientes se
    # cierran con `stack` al apagar.
    gateway = build_gateway(settings, stack)
    reranker: Reranker | None = None
    if settings.reranker == "local":
        reranker = LocalOverlapReranker()
    elif settings.reranker == "cohere":
        cohere = CohereReranker(
            settings.cohere_api_key.get_secret_value(),
            model=settings.cohere_rerank_model,
            timeout_seconds=settings.rerank_timeout_seconds,
            use_system_truststore=settings.rerank_use_system_truststore,
        )
        stack.push_async_callback(cohere.aclose)
        reranker = cohere
    budget = BudgetTracker(
        sessions,
        daily_budget_usd=settings.daily_budget_usd,
        alert_threshold=settings.budget_alert_threshold,
    )
    rag = RagAgent(
        pool,
        embedder,
        gateway,
        budget=budget,
        allowed_domains=frozenset(settings.allowed_link_domains),
        top_k=settings.retrieval_top_k,
        candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        rrf_vector_weight=settings.rrf_vector_weight,
        rrf_lexical_weight=settings.rrf_lexical_weight,
        reranker=reranker,
        embed_budget_seconds=settings.embedding_budget_seconds,
        turn_budget_seconds=settings.turn_budget_standard_seconds,
        retrieval_budget_seconds=settings.retrieval_budget_seconds,
        pii_redaction_enabled=settings.pii_redaction_enabled,
    )
    sender = HttpWhatsAppSender(
        settings.whatsapp_api_base_url,
        settings.whatsapp_access_token.get_secret_value(),
        timeout_seconds=settings.llm_timeout_seconds,
    )
    stack.push_async_callback(sender.aclose)

    crm: CRMClient
    if settings.crm_base_url:
        http_crm = HttpCRMClient(
            settings.crm_base_url,
            settings.crm_api_token.get_secret_value(),
            timeout_seconds=settings.llm_timeout_seconds,
        )
        stack.push_async_callback(http_crm.aclose)
        crm = http_crm
    else:
        crm = StubCRMClient()

    alerts: SignedWebhookAlertClient | None = None
    if settings.internal_alert_webhook_url:
        alerts = SignedWebhookAlertClient(
            settings.internal_alert_webhook_url,
            settings.internal_alert_secret.get_secret_value(),
            timeout_seconds=settings.llm_timeout_seconds,
        )
        stack.push_async_callback(alerts.aclose)

    hitl = PendingActionStore(redis, ttl_seconds=settings.hitl_ttl_seconds)
    executor = ToolExecutor(
        pool=pool,
        embedder=embedder,
        crm=crm,
        hitl=hitl,
        reranker=reranker,
        timeout_seconds=settings.tool_timeout_seconds,
        embed_budget_seconds=settings.embedding_budget_seconds,
        top_k=settings.retrieval_top_k,
        candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        rrf_vector_weight=settings.rrf_vector_weight,
        rrf_lexical_weight=settings.rrf_lexical_weight,
    )
    orchestrator = AgentOrchestrator(
        rag,
        RuleRouter(agentic_enabled=settings.agentic_llm_planner_enabled),
        executor,
        hitl,
        max_tool_steps=settings.max_tool_steps,
        hitl_ttl_seconds=settings.hitl_ttl_seconds,
        turn_budget_standard_seconds=settings.turn_budget_standard_seconds,
        turn_budget_agentic_seconds=settings.turn_budget_agentic_seconds,
        llm_planner=LLMPlanner(gateway) if settings.agentic_llm_planner_enabled else None,
        budget=budget,
        pii_redaction_enabled=settings.pii_redaction_enabled,
    )
    processor = MessageProcessor(
        orchestrator,
        sessions,
        sender,
        crm,
        alerts=alerts,
        user_limit=settings.rate_limit_user_per_minute,
        tenant_limit=settings.rate_limit_tenant_per_minute,
        max_chars=settings.max_message_chars,
    )
    async def check_ready() -> dict[str, bool]:
        timeout = settings.readiness_timeout_seconds

        async def _check_postgres() -> bool:
            try:
                async with asyncio.timeout(timeout):
                    async with pool.connection(timeout=timeout) as conn:
                        async with conn.cursor() as cur:
                            await cur.execute("SELECT 1")
                            row = await cur.fetchone()
                            return bool(row and row[0] == 1)
            except Exception:
                return False

        async def _check_redis() -> bool:
            try:
                async with asyncio.timeout(timeout):
                    result = redis.ping()
                    pong = await result if inspect.isawaitable(result) else result
                    return bool(pong)
            except Exception:
                return False

        pg_ok, redis_ok = await asyncio.gather(_check_postgres(), _check_redis())
        return {"postgres": pg_ok, "redis": redis_ok}

    runner = BackgroundRunner(settings.webhook_max_concurrency, settings.webhook_max_pending)
    return Container(
        settings=settings,
        processor=processor,
        runner=runner,
        readiness_check=check_ready,
    )
