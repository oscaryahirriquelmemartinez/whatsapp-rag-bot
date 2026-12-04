"""Solicitudes pendientes de confirmación humana (HITL) en Redis, con TTL corto."""

import uuid
from typing import Any

from src.memory.session import hash_identifier
from src.schemas.tools import Lang, PendingAction, ToolName


class PendingActionStore:
    """Una acción pendiente por (tenant_id, user_hash). `consume` es atómico (GETDEL)."""

    def __init__(self, redis: Any, *, prefix: str = "rag", ttl_seconds: int = 120) -> None:
        self._redis = redis
        self._prefix = prefix
        self._ttl = ttl_seconds

    def _key(self, tenant_id: str, user_id: str) -> str:
        return f"{self._prefix}:hitl:{tenant_id}:{hash_identifier(user_id)}"

    async def request(
        self, tenant_id: str, user_id: str, tool: ToolName, args: dict[str, Any], language: Lang
    ) -> PendingAction:
        action = PendingAction(
            action_id=uuid.uuid4().hex, tool=tool, args=args, language=language
        )
        await self._redis.set(self._key(tenant_id, user_id), action.model_dump_json(), ex=self._ttl)
        return action

    async def peek(self, tenant_id: str, user_id: str) -> PendingAction | None:
        raw = await self._redis.get(self._key(tenant_id, user_id))
        return PendingAction.model_validate_json(raw) if raw else None

    async def consume(self, tenant_id: str, user_id: str) -> PendingAction | None:
        """Lee y borra en una sola operación: una confirmación nunca se ejecuta dos veces."""
        raw = await self._redis.getdel(self._key(tenant_id, user_id))
        return PendingAction.model_validate_json(raw) if raw else None
