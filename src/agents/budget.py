"""Seguimiento de gasto diario del LLM con alerta estructurada al superar el umbral (80%)."""

from collections.abc import Callable
from datetime import UTC, datetime

from src.memory.session import SessionStore
from src.observability.logging import get_logger
from src.schemas.agent import LLMUsage

logger = get_logger("whatsapp_rag_bot.budget")


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class BudgetTracker:
    def __init__(
        self,
        store: SessionStore,
        *,
        daily_budget_usd: float,
        alert_threshold: float = 0.8,
        today: Callable[[], str] = _today,
    ) -> None:
        self._store = store
        self._budget = daily_budget_usd
        self._threshold = alert_threshold
        self._today = today

    async def is_exhausted(self) -> bool:
        return await self._store.get_spend(self._today()) >= self._budget

    async def record(self, usage: LLMUsage) -> float:
        """Registra el gasto, loguea tokens/costo y alerta una vez al día al cruzar el umbral."""
        day = self._today()
        total = await self._store.add_spend(day, usage.cost_usd)
        logger.info(
            "llm_usage",
            extra={
                "provider": usage.provider,
                "llm_model": usage.model,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cost_usd": round(usage.cost_usd, 6),
                "estimated_cost_usd": round(usage.estimated_cost_usd, 6),
                "latency_ms": usage.latency_ms,
                "ttft_ms": usage.ttft_ms,
                "daily_spend_usd": round(total, 6),
                "fallback_used": usage.fallback_used,
            },
        )
        if total >= self._budget * self._threshold and await self._store.mark_alert_sent(day):
            logger.warning(
                "budget_alert",
                extra={
                    "daily_spend_usd": round(total, 6),
                    "daily_budget_usd": self._budget,
                    "threshold": self._threshold,
                    "used_fraction": round(total / self._budget, 4),
                },
            )
        return total
