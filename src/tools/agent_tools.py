"""Herramientas tipadas del agente. Las acciones destructivas pasan por HITL."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ValidationError

from src.agents.schedule import evaluate_support_schedule
from src.memory.hitl import PendingActionStore
from src.observability.logging import get_logger
from src.observability.tracing import stage
from src.retrieval.embeddings import Embedder, EmbeddingError
from src.retrieval.rerank import Reranker
from src.retrieval.search import RetrievalTimeoutError, search_with_status
from src.schemas.chat import HandoffData
from src.schemas.retrieval import SearchRequest
from src.schemas.tools import (
    BusinessHoursArgs,
    CrmCancelOrderArgs,
    CrmCreateTicketArgs,
    CrmLookupArgs,
    PendingAction,
    SearchKnowledgeArgs,
    ToolContext,
    ToolName,
    ToolResult,
)
from src.tools.crm import (
    CancelOrderRequest,
    CircuitOpenError,
    CRMClient,
    SupportTicketRequest,
)

logger = get_logger("whatsapp_rag_bot.tools")

Handler = Callable[[Any, ToolContext], Awaitable[ToolResult]]


@dataclass(frozen=True)
class ToolSpec:
    name: ToolName
    args_model: type[BaseModel]
    description: str
    destructive: bool = False


CATALOG: dict[ToolName, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec("search_knowledge", SearchKnowledgeArgs, "Busca en la base de conocimiento."),
        ToolSpec("check_business_hours", BusinessHoursArgs, "Horario de soporte humano."),
        ToolSpec("crm_lookup", CrmLookupArgs, "Consulta los datos del cliente en el CRM."),
        ToolSpec("crm_create_ticket", CrmCreateTicketArgs, "Crea un ticket de soporte."),
        ToolSpec(
            "crm_cancel_order",
            CrmCancelOrderArgs,
            "Cancela un pedido (destructiva: exige confirmación humana).",
            destructive=True,
        ),
    ]
}


class ToolExecutor:
    def __init__(
        self,
        *,
        pool: AsyncConnectionPool[Any],
        embedder: Embedder,
        crm: CRMClient,
        hitl: PendingActionStore,
        reranker: Reranker | None = None,
        timeout_seconds: float = 5.0,
        embed_budget_seconds: float | None = 1.5,
        top_k: int = 5,
        candidates: int = 20,
        rrf_k: int = 60,
        rrf_vector_weight: float = 1.0,
        rrf_lexical_weight: float = 0.75,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._crm = crm
        self._hitl = hitl
        self._reranker = reranker
        self._timeout = timeout_seconds
        self._embed_budget = embed_budget_seconds
        self._top_k = top_k
        self._candidates = candidates
        self._rrf_k = rrf_k
        self._rrf_weights = (rrf_vector_weight, rrf_lexical_weight)
        self._clock = clock
        self._handlers: dict[ToolName, Handler] = {
            "search_knowledge": self._search_knowledge,
            "check_business_hours": self._business_hours,
            "crm_lookup": self._crm_lookup,
            "crm_create_ticket": self._crm_create_ticket,
            "crm_cancel_order": self._crm_cancel_order,
        }

    @staticmethod
    def catalog() -> list[ToolSpec]:
        return list(CATALOG.values())

    async def execute(self, name: str, raw_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Valida y ejecuta. Las destructivas solo registran la solicitud HITL."""
        spec = CATALOG.get(name)  # type: ignore[call-overload]
        if spec is None:
            return self._error("search_knowledge", schema_error=True)
        with stage("tool_call", tool=name) as span:
            try:
                args = spec.args_model.model_validate(raw_args)
            except ValidationError:
                span.set("tool_status", "error")
                span.set("schema_error", True)
                return self._error(spec.name, schema_error=True)
            if spec.destructive:
                pending = await self._hitl.request(
                    ctx.tenant_id, ctx.user_id, spec.name, args.model_dump(), ctx.language
                )
                span.set("tool_status", "hitl_pending")
                # El prompt de confirmación se arma con lo que REALMENTE se ejecutará.
                order = pending.args.get("order_id")
                return ToolResult(
                    tool=spec.name,
                    status="hitl_pending",
                    data={
                        "action_id": pending.action_id,
                        "order_id": str(order) if order is not None else None,
                    },
                )
            result = await self._run(spec.name, args, ctx)
            span.set("tool_status", result.status)
            return result

    async def execute_confirmed(self, pending: PendingAction, ctx: ToolContext) -> ToolResult:
        """Ejecuta una acción ya confirmada por el usuario (revalida los argumentos)."""
        spec = CATALOG[pending.tool]
        with stage("tool_call", tool=spec.name, confirmed=True) as span:
            try:
                args = spec.args_model.model_validate(pending.args)
            except ValidationError:
                span.set("tool_status", "error")
                return self._error(spec.name, schema_error=True)
            confirmed_ctx = ctx.model_copy(update={"message_id": pending.action_id})
            result = await self._run(spec.name, args, confirmed_ctx)
            span.set("tool_status", result.status)
            return result

    async def _run(self, name: ToolName, args: Any, ctx: ToolContext) -> ToolResult:
        try:
            async with asyncio.timeout(self._timeout):
                return await self._handlers[name](args, ctx)
        except (
            TimeoutError,
            httpx.HTTPError,
            CircuitOpenError,
            EmbeddingError,
            RetrievalTimeoutError,
        ) as exc:
            logger.warning("tool_failed", extra={"tool": name, "error_type": type(exc).__name__})
            return self._error(name)

    @staticmethod
    def _error(name: ToolName, *, schema_error: bool = False) -> ToolResult:
        return ToolResult(tool=name, status="error", schema_error=schema_error)

    # --- handlers ---------------------------------------------------------------------------
    async def _search_knowledge(self, args: SearchKnowledgeArgs, ctx: ToolContext) -> ToolResult:
        outcome = await search_with_status(
            self._pool,
            self._embedder,
            SearchRequest(
                tenant_id=ctx.tenant_id,
                query=args.query,
                top_k=self._top_k,
                acl_groups=ctx.acl_groups,
            ),
            candidates=self._candidates,
            rrf_k=self._rrf_k,
            rrf_vector_weight=self._rrf_weights[0],
            rrf_lexical_weight=self._rrf_weights[1],
            embed_budget_seconds=self._embed_budget,
            reranker=self._reranker,
        )
        top = outcome.chunks[0] if outcome.chunks else None
        snippet = " ".join(c.content[:240] for c in outcome.chunks[:3])
        return ToolResult(
            tool="search_knowledge",
            status="ok",
            summary=snippet,
            data={
                "hits": len(outcome.chunks),
                "top_source": top.source_id if top else None,
                "degraded": outcome.degraded,
            },
        )

    async def _business_hours(self, args: BusinessHoursArgs, ctx: ToolContext) -> ToolResult:
        schedule = evaluate_support_schedule(self._clock())
        return ToolResult(
            tool="check_business_hours",
            status="ok",
            data={
                "human_available": schedule.human_available,
                "reason": schedule.reason,
                "next_open": schedule.next_open.isoformat(),
            },
        )

    async def _crm_lookup(self, args: CrmLookupArgs, ctx: ToolContext) -> ToolResult:
        profile = await self._crm.get_lead_profile(ctx.user_id)
        if profile is None:
            return ToolResult(tool="crm_lookup", status="ok", data={"found": False})
        return ToolResult(
            tool="crm_lookup",
            status="ok",
            data={
                "found": True,
                "nombre": profile.nombre,
                "numero_de_pedido": profile.numero_de_pedido,
                "nombre_de_la_agencia": profile.nombre_de_la_agencia,
            },
        )

    async def _crm_create_ticket(self, args: CrmCreateTicketArgs, ctx: ToolContext) -> ToolResult:
        handoff = HandoffData()
        profile = await self._crm.get_lead_profile(ctx.user_id)
        if profile is not None:
            handoff = profile.to_handoff_data()
        schedule = evaluate_support_schedule(self._clock())
        ticket = await self._crm.create_support_ticket(
            SupportTicketRequest(
                tenant_id=ctx.tenant_id,
                phone=ctx.user_id,
                language=ctx.language,
                summary=args.summary,
                handoff=handoff,
                after_hours=not schedule.human_available,
                idempotency_key=f"{ctx.tenant_id}:{ctx.message_id}:ticket",
            )
        )
        return ToolResult(
            tool="crm_create_ticket",
            status="ok",
            data={"ticket_id": ticket.ticket_id, "after_hours": not schedule.human_available},
        )

    async def _crm_cancel_order(self, args: CrmCancelOrderArgs, ctx: ToolContext) -> ToolResult:
        response = await self._crm.cancel_order(
            CancelOrderRequest(
                tenant_id=ctx.tenant_id,
                phone=ctx.user_id,
                order_id=args.order_id,
                reason=args.reason,
                idempotency_key=f"{ctx.tenant_id}:{ctx.message_id}:cancel",
            )
        )
        confirmed = response.status.strip().lower() in {"cancelled", "canceled"}
        same_order = response.order_id.strip().upper() == args.order_id.upper()
        if not (confirmed and same_order):
            # El CRM no confirmó ESTA cancelación: nunca se le dice al usuario que se hizo.
            logger.warning("cancel_not_confirmed", extra={"crm_status": response.status[:32]})
            return ToolResult(
                tool="crm_cancel_order",
                status="error",
                data={"order_id": args.order_id, "order_status": response.status[:32]},
            )
        return ToolResult(
            tool="crm_cancel_order",
            status="ok",
            data={"order_id": args.order_id, "order_status": "cancelled"},
        )
