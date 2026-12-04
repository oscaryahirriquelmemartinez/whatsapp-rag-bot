"""Contexto del turno propagado por `contextvars` a logs y spans (nunca PII en claro)."""

from contextvars import ContextVar, Token
from dataclasses import dataclass


@dataclass(frozen=True)
class TurnContext:
    request_id: str
    tenant_id: str
    user_hash: str


_current: ContextVar[TurnContext | None] = ContextVar("turn_context", default=None)


def set_turn_context(ctx: TurnContext) -> Token[TurnContext | None]:
    return _current.set(ctx)


def reset_turn_context(token: Token[TurnContext | None]) -> None:
    _current.reset(token)


def current_context() -> TurnContext | None:
    return _current.get()
