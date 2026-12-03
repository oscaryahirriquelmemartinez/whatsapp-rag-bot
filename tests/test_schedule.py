from datetime import datetime
from zoneinfo import ZoneInfo

from src.agents.schedule import evaluate_support_schedule, get_after_hours_handoff_notice

CDMX = ZoneInfo("America/Mexico_City")


def at(day: int, hour: int, minute: int = 0) -> datetime:
    # Diciembre 2026: 7=lunes, 11=viernes, 12=sábado
    return datetime(2026, 12, day, hour, minute, tzinfo=CDMX)


def test_monday_10_available() -> None:
    result = evaluate_support_schedule(at(7, 10))
    assert result.human_available and result.reason == "available"
    assert result.bot_available


def test_friday_1759_available() -> None:
    assert evaluate_support_schedule(at(11, 17, 59)).human_available


def test_friday_1800_after_hours() -> None:
    result = evaluate_support_schedule(at(11, 18))
    assert not result.human_available
    assert result.reason == "after_hours"
    assert result.bot_available
    assert result.next_open == at(14, 9)


def test_saturday_noon_weekend() -> None:
    result = evaluate_support_schedule(at(12, 12))
    assert not result.human_available
    assert result.reason == "weekend"
    assert result.next_open == at(14, 9)


def test_utc_input_is_converted() -> None:
    utc = ZoneInfo("UTC")
    assert evaluate_support_schedule(datetime(2026, 12, 7, 16, 0, tzinfo=utc)).human_available


def test_notices() -> None:
    assert "TCK-1" in get_after_hours_handoff_notice("es", "TCK-1")
    assert "offline" in get_after_hours_handoff_notice("en", "TCK-1")
