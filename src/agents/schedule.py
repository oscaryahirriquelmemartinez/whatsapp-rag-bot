"""Horario de soporte humano (determinista, Python puro). El bot opera 24/7."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

SUPPORT_TZ = ZoneInfo("America/Mexico_City")
OPEN_TIME = time(9, 0)
CLOSE_TIME = time(18, 0)
_WEEKDAYS = range(0, 5)  # lunes=0 ... viernes=4


@dataclass(frozen=True)
class SupportSchedule:
    human_available: bool
    bot_available: bool
    reason: Literal["available", "after_hours", "weekend"]
    next_open: datetime


def _next_opening(local: datetime) -> datetime:
    day = local.date()
    if local.weekday() in _WEEKDAYS and local.time() < OPEN_TIME:
        return datetime.combine(day, OPEN_TIME, tzinfo=SUPPORT_TZ)
    day += timedelta(days=1)
    while day.weekday() not in _WEEKDAYS:
        day += timedelta(days=1)
    return datetime.combine(day, OPEN_TIME, tzinfo=SUPPORT_TZ)


def evaluate_support_schedule(now: datetime) -> SupportSchedule:
    """Evalúa si hay humanos disponibles (L-V 09:00-18:00 CDMX; 18:00 ya es fuera de horario)."""
    if now.tzinfo is None:
        raise ValueError("`now` debe incluir zona horaria")
    local = now.astimezone(SUPPORT_TZ)
    if local.weekday() not in _WEEKDAYS:
        reason: Literal["available", "after_hours", "weekend"] = "weekend"
    elif OPEN_TIME <= local.time() < CLOSE_TIME:
        reason = "available"
    else:
        reason = "after_hours"
    return SupportSchedule(
        human_available=reason == "available",
        bot_available=True,
        reason=reason,
        next_open=_next_opening(local),
    )


def get_after_hours_handoff_notice(language: Literal["es", "en"], ticket_id: str) -> str:
    if language == "en":
        return (
            f"Our human support team is currently offline (Mon-Fri, 9:00-18:00 Mexico City time). "
            f"We created ticket {ticket_id} and an agent will contact you when we reopen."
        )
    return (
        f"Nuestro equipo de soporte humano está fuera de horario (L-V, 09:00-18:00, hora de "
        f"Ciudad de México). Creamos el ticket {ticket_id} y un agente te contactará al reabrir."
    )
