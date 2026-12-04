"""Procesamiento de un mensaje entrante: idempotencia, límites, RAG, respuesta y handoff."""

import asyncio
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

import httpx

from src.agents.schedule import evaluate_support_schedule, get_after_hours_handoff_notice
from src.memory.session import SessionStore, hash_identifier
from src.observability.context import TurnContext, reset_turn_context, set_turn_context
from src.observability.logging import get_logger
from src.observability.tracing import stage
from src.schemas.agent import AgentResult
from src.schemas.chat import HandoffData
from src.schemas.memory import HistoryMessage
from src.schemas.whatsapp import InboundMessage
from src.tools.crm import (
    CircuitOpenError,
    CRMClient,
    SignedWebhookAlertClient,
    SupervisorAlertPayload,
    SupportTicketRequest,
)
from src.tools.whatsapp import WhatsAppSender

logger = get_logger("whatsapp_rag_bot.conversation")

Outcome = Literal["replied", "handoff", "duplicate", "rate_limited", "too_long", "error"]

_TEXT = {
    "too_long": {
        "es": "Tu mensaje es demasiado largo. Por favor envíalo más corto.",
        "en": "Your message is too long. Please send a shorter one.",
    },
    "handoff": {
        "es": "Te conectamos con un agente humano. Tu ticket es {ticket}.",
        "en": "We are connecting you with a human agent. Your ticket is {ticket}.",
    },
    "handoff_no_ticket": {
        "es": "Un agente humano te contactará pronto. Gracias por tu paciencia.",
        "en": "A human agent will contact you soon. Thank you for your patience.",
    },
}


def sanitize_text(text: str) -> str:
    """Normaliza y elimina caracteres de control (conserva saltos de línea y tabulaciones)."""
    normalized = unicodedata.normalize("NFKC", text)
    blocked = {"Cc", "Cf", "Cs"}
    return "".join(
        ch for ch in normalized if ch in "\n\t" or unicodedata.category(ch) not in blocked
    ).strip()


class TurnHandler(Protocol):
    """Contrato del agente que resuelve un turno (RagAgent u orquestador)."""

    async def answer(
        self,
        tenant_id: str,
        question: str,
        history: list[HistoryMessage],
        *,
        user_id: str,
        message_id: str = "",
    ) -> AgentResult: ...


@dataclass
class _Progress:
    replied: bool = False


class MessageProcessor:
    def __init__(
        self,
        agent: TurnHandler,
        sessions: SessionStore,
        sender: WhatsAppSender,
        crm: CRMClient,
        *,
        alerts: SignedWebhookAlertClient | None = None,
        user_limit: int = 10,
        tenant_limit: int = 120,
        max_chars: int = 1_000,
    ) -> None:
        self._agent = agent
        self._sessions = sessions
        self._sender = sender
        self._crm = crm
        self._alerts = alerts
        self._user_limit = user_limit
        self._tenant_limit = tenant_limit
        self._max_chars = max_chars

    async def process(self, message: InboundMessage, request_id: str) -> Outcome:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        info: dict[str, Any] = {}
        outcome: Outcome = "error"
        action: str | None = None
        user_hash = hash_identifier(message.user_id)[:12]
        token = set_turn_context(TurnContext(request_id, message.tenant_id, user_hash))
        try:
            with stage("turn") as turn:
                try:
                    outcome, action = await self._process(message, timings, info)
                except Exception as exc:  # frontera del webhook: nunca propagar trazas
                    logger.error("message_failed", extra={"error_type": type(exc).__name__})
                    outcome = "error"
                turn.set("outcome", outcome)
                turn.set("route", info.get("route"))
        finally:
            timings["total"] = (time.perf_counter() - started) * 1000
            logger.info(
                "message_processed",
                extra={
                    "request_id": request_id,
                    "tenant_id": message.tenant_id,
                    "user_hash": user_hash,
                    "outcome": outcome,
                    "action": action,
                    "timings_ms": {k: round(v, 1) for k, v in timings.items()},
                    **info,
                },
            )
            reset_turn_context(token)
        return outcome

    async def _process(
        self, message: InboundMessage, timings: dict[str, float], info: dict[str, Any]
    ) -> tuple[Outcome, str | None]:
        tenant, message_id = message.tenant_id, message.message_id
        with stage("memory", op="claim") as mem:
            claimed = await self._sessions.claim_message(tenant, message_id)
            mem.set("claimed", claimed)
        if not claimed:
            return "duplicate", None

        progress = _Progress()
        try:
            result = await self._handle(message, timings, progress, info)
        except (Exception, asyncio.CancelledError):
            # Sin respuesta al usuario -> liberar para que el reintento del webhook proceda.
            # Con respuesta ya enviada -> dejar `done` para no duplicarla.
            if progress.replied:
                await self._finish(tenant, message_id)
            else:
                await self._sessions.release_message(tenant, message_id)
            raise
        await self._finish(tenant, message_id)  # incluye rate_limited: el bloqueo se mantiene
        return result

    async def _finish(self, tenant: str, message_id: str) -> None:
        try:
            await self._sessions.complete_message(tenant, message_id)
        except Exception as exc:  # el claim `in_progress` expirará solo
            logger.error("complete_message_failed", extra={"error_type": type(exc).__name__})

    async def _handle(
        self,
        message: InboundMessage,
        timings: dict[str, float],
        progress: "_Progress",
        info: dict[str, Any],
    ) -> tuple[Outcome, str | None]:
        tenant, user = message.tenant_id, message.user_id
        text = sanitize_text(message.text)
        if not text:
            return "error", None
        if len(text) > self._max_chars:
            await self._send(message, _TEXT["too_long"]["es"])
            progress.replied = True
            return "too_long", None

        with stage("memory", op="rate_limit") as mem:
            limit = await self._sessions.check_rate_limit(
                tenant, user, user_limit=self._user_limit, tenant_limit=self._tenant_limit
            )
            mem.set("allowed", limit.allowed)
        if not limit.allowed:
            logger.warning("rate_limited", extra={"tenant_id": tenant, "scope": limit.scope})
            return "rate_limited", None

        with stage("memory", op="history"):
            history = await self._sessions.get_history(tenant, user)
        result = await self._agent.answer(
            tenant, text, history, user_id=user, message_id=message.message_id
        )
        timings.update(result.timings_ms)
        decision = result.decision
        info.update(
            route=result.route,
            tool_steps=result.tool_steps,
            tool_outcomes=result.tool_outcomes,
            retrieval_degraded=result.retrieval_degraded,
            schema_errors=result.schema_errors,
        )
        if result.usage is not None:
            info.update(
                llm_model=result.usage.model,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                cost_usd=round(result.usage.cost_usd, 6),
            )

        started = time.perf_counter()
        if decision.action == "answer" and decision.answer:
            reply = decision.answer
            await self._send(message, reply)
            progress.replied = True
            outcome: Outcome = "replied"
        else:
            reply = await self._handoff(
                message,
                decision.language,
                decision.user_angry,
                decision.handoff_reason or "handoff",
            )
            await self._send(message, reply)
            progress.replied = True
            outcome = "handoff"
        timings["delivery"] = (time.perf_counter() - started) * 1000

        if result.guardrail is None:  # no se guarda el intento de ataque en el historial
            await self._sessions.append_history(
                tenant,
                user,
                [
                    HistoryMessage(role="user", content=text),
                    HistoryMessage(role="assistant", content=reply),
                ],
            )
        return outcome, decision.action

    async def _send(self, message: InboundMessage, body: str) -> None:
        with stage("whatsapp_send"):
            await self._sender.send_text(message.phone_number_id, message.user_id, body)

    async def _handoff(
        self,
        message: InboundMessage,
        language: Literal["es", "en"],
        angry: bool,
        reason: str,
    ) -> str:
        handoff = HandoffData()
        try:
            profile = await self._crm.get_lead_profile(message.user_id)
            if profile is not None:
                handoff = profile.to_handoff_data()
        except (httpx.HTTPError, CircuitOpenError):
            logger.warning("crm_lookup_failed")

        schedule = evaluate_support_schedule(datetime.now(UTC))
        ticket_id: str | None = None
        try:
            ticket = await self._crm.create_support_ticket(
                SupportTicketRequest(
                    tenant_id=message.tenant_id,
                    phone=message.user_id,
                    language=language,
                    summary=f"handoff:{reason}",
                    handoff=handoff,
                    after_hours=not schedule.human_available,
                    idempotency_key=f"{message.tenant_id}:{message.message_id}",
                )
            )
            ticket_id = ticket.ticket_id
        except (httpx.HTTPError, CircuitOpenError):
            logger.error("ticket_creation_failed", extra={"tenant_id": message.tenant_id})

        if angry and self._alerts is not None:
            try:
                await self._alerts.send(
                    SupervisorAlertPayload(
                        tenant_id=message.tenant_id,
                        reason="angry_user",
                        severity="warning",
                        ticket_id=ticket_id,
                    )
                )
            except httpx.HTTPError:
                logger.error("supervisor_alert_failed")

        if ticket_id is None:
            return _TEXT["handoff_no_ticket"][language]
        if not schedule.human_available:
            return get_after_hours_handoff_notice(language, ticket_id)
        return _TEXT["handoff"][language].format(ticket=ticket_id)
