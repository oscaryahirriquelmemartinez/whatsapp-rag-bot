"""Orquestación progresiva: guardrails, HITL pendiente, router y RAG determinista o herramientas."""

import asyncio

from src.agents.budget import BudgetTracker
from src.agents.guardrails import REFUSAL, detect_prompt_extraction, redact_user_message
from src.agents.hitl import is_unambiguous_confirmation
from src.agents.rag import RagAgent, detect_language
from src.agents.replies import (
    ask_order_number,
    cancelled_notice,
    confirmation_prompt,
    render_tool_result,
)
from src.agents.router import Router
from src.agents.tool_loop import LoopOutcome, LoopState, Planner, RulePlanner, ToolLoop
from src.memory.hitl import PendingActionStore
from src.observability.logging import get_logger
from src.observability.tracing import record_redaction, stage
from src.schemas.agent import AgentResult
from src.schemas.chat import RAGDecision
from src.schemas.memory import HistoryMessage
from src.schemas.tools import Lang, PendingAction, RouteDecision, ToolContext, ToolResult
from src.tools.agent_tools import ToolExecutor

logger = get_logger("whatsapp_rag_bot.orchestrator")


def _answer(text: str, lang: Lang) -> RAGDecision:
    return RAGDecision(action="answer", language=lang, confidence=1.0, answer=text)


def _handoff(reason: str, lang: Lang, *, angry: bool = False) -> RAGDecision:
    return RAGDecision(
        action="handoff", language=lang, confidence=1.0, handoff_reason=reason, user_angry=angry
    )


def _labels(results: list[ToolResult]) -> list[str]:
    return [f"{r.tool}:{r.status}" for r in results]


class AgentOrchestrator:
    def __init__(
        self,
        rag: RagAgent,
        router: Router,
        executor: ToolExecutor,
        hitl: PendingActionStore,
        *,
        max_tool_steps: int = 5,
        hitl_ttl_seconds: int = 120,
        turn_budget_standard_seconds: float = 5.0,
        turn_budget_agentic_seconds: float = 20.0,
        rule_planner: Planner | None = None,
        llm_planner: Planner | None = None,
        budget: BudgetTracker | None = None,
        pii_redaction_enabled: bool = True,
    ) -> None:
        self._rag = rag
        self._router = router
        self._executor = executor
        self._hitl = hitl
        self._loop = ToolLoop(executor, max_tool_steps=max_tool_steps)
        self._hitl_ttl = hitl_ttl_seconds
        self._standard = turn_budget_standard_seconds
        self._agentic = turn_budget_agentic_seconds
        self._rule_planner = rule_planner or RulePlanner()
        self._llm_planner = llm_planner
        self._budget = budget
        self._pii_redaction = pii_redaction_enabled

    async def answer(
        self,
        tenant_id: str,
        question: str,
        history: list[HistoryMessage],
        *,
        user_id: str,
        message_id: str = "",
        acl_groups: list[str] | None = None,
    ) -> AgentResult:
        language: Lang = detect_language(question)
        with stage("guardrails") as guard:
            blocked = detect_prompt_extraction(question)
            guard.set("blocked", blocked)
            redaction = redact_user_message(question, enabled=self._pii_redaction)
            record_redaction(guard, redaction.counts)
        if blocked:
            logger.warning("prompt_extraction_blocked", extra={"tenant_id": tenant_id})
            return AgentResult(
                decision=_answer(REFUSAL[language], language),
                guardrail="prompt_extraction",
                route="guardrail",
            )

        ctx = ToolContext(
            tenant_id=tenant_id,
            user_id=user_id,
            message_id=message_id,
            language=language,
            acl_groups=acl_groups or [],
        )

        with stage("memory", op="hitl_consume") as mem:
            pending = await self._hitl.consume(tenant_id, user_id)
            mem.set("hitl_pending", pending is not None)
        if pending is not None:
            return await self._resolve_pending(pending, question, ctx)

        with stage("router") as routing:
            decision = self._router.route(question)
            routing.set("route", decision.route)
            routing.set("confidence", decision.confidence)

        if decision.route == "rag":
            result = await self._rag.answer(
                tenant_id,
                redaction.text,  # hacia el LLM externo solo viaja la versión redactada
                history,
                acl_groups=acl_groups,
                user_id=user_id,
                message_id=message_id,
                budget_seconds=self._standard,
            )
            return result.model_copy(update={"route": "rag"})
        if decision.route == "human_handoff":
            return AgentResult(
                decision=_handoff("user_requested_human", decision.language), route="human_handoff"
            )
        if decision.route == "cancel_order" and decision.params.order_id is None:
            return AgentResult(
                decision=_answer(ask_order_number(decision.language), decision.language),
                route="cancel_order",
            )
        return await self._run_tools(decision, question, ctx, llm_text=redaction.text)

    async def _resolve_pending(
        self, pending_action: PendingAction, question: str, ctx: ToolContext
    ) -> AgentResult:
        lang = pending_action.language
        if not is_unambiguous_confirmation(question):
            # Cualquier otra respuesta rechaza la acción (el estado ya se consumió).
            return AgentResult(
                decision=_answer(cancelled_notice(lang), lang),
                route="hitl_cancel",
                tool_outcomes=[f"{pending_action.tool}:cancelled"],
            )
        result = await self._executor.execute_confirmed(
            pending_action, ctx.model_copy(update={"language": lang})
        )
        text = render_tool_result(result, lang)
        return AgentResult(
            decision=_answer(text, lang),
            route="hitl_confirm",
            tool_steps=1,
            tool_outcomes=_labels([result]),
            schema_errors=int(result.schema_error),
        )

    async def _run_tools(
        self,
        decision: RouteDecision,
        question: str,
        ctx: ToolContext,
        *,
        llm_text: str | None = None,
    ) -> AgentResult:
        lang = decision.language
        agentic = decision.route == "agentic"
        budget = self._agentic if agentic else self._standard
        planner = self._rule_planner
        text = question  # el planificador determinista no sale del proceso
        if agentic and self._llm_planner is not None:
            # Presupuesto diario agotado: se degrada al planificador determinista (sin LLM).
            if self._budget is not None and await self._budget.is_exhausted():
                logger.warning("llm_planner_degraded_budget_exhausted")
            else:
                planner = self._llm_planner
                # El planificador LLM solo ve la versión redactada.
                text = question if llm_text is None else llm_text
        state = LoopState(ctx=ctx, text=text, route=decision)
        try:
            try:
                async with asyncio.timeout(budget):
                    outcome = await self._loop.run(state, planner, budget_seconds=budget)
            finally:
                await self._record_usages(state)  # fuera del timeout: no se pierde lo facturado
        except TimeoutError:
            logger.warning("turn_deadline_exceeded", extra={"route": decision.route})
            return AgentResult(
                decision=_handoff("turn_deadline", lang),
                route=decision.route,
                tool_outcomes=_labels(state.results),
            )
        return self._compose(decision, outcome)

    async def _record_usages(self, state: LoopState) -> None:
        if self._budget is None:
            return
        for usage in state.usages:
            try:
                await self._budget.record(usage)
            except Exception:  # noqa: BLE001 - contabilidad best-effort: no tumba el turno
                logger.warning("budget_record_failed")
        state.usages.clear()

    def _compose(self, decision: RouteDecision, outcome: LoopOutcome) -> AgentResult:
        lang = decision.language

        def build(result_decision: RAGDecision) -> AgentResult:
            return AgentResult(
                decision=result_decision,
                route=decision.route,
                tool_steps=outcome.steps,
                tool_outcomes=_labels(outcome.results),
                schema_errors=outcome.schema_errors,
            )

        if outcome.status == "hitl_pending":
            pending = outcome.results[-1]
            order = str(pending.data.get("order_id") or "?")  # lo almacenado, no lo del router
            if pending.tool == "crm_cancel_order":
                label = f"cancelar el pedido {order}" if lang == "es" else f"cancel order {order}"
            else:
                label = pending.tool
            return build(_answer(confirmation_prompt(label, self._hitl_ttl, lang), lang))
        if outcome.status == "step_limit":
            return build(_handoff("tool_step_limit", lang))
        if outcome.status == "error":
            return build(_handoff("planner_error", lang))
        results = outcome.results
        if not results or all(r.status == "error" for r in results):
            return build(_handoff("tool_error", lang))
        text = "\n".join(t for t in (render_tool_result(r, lang) for r in results) if t)
        if not text:
            return build(_handoff("tool_error", lang))
        return build(_answer(text, lang))
