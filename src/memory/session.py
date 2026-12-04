"""Estado de conversación en Redis: idempotencia, historial corto y rate limiting."""

import hashlib
from typing import Any

from src.schemas.memory import HistoryMessage, RateLimitResult


def hash_identifier(value: str) -> str:
    """Los identificadores de usuario (teléfonos) nunca se guardan en claro en las claves."""
    return hashlib.sha256(value.encode()).hexdigest()[:24]


class SessionStore:
    """Todas las claves incluyen `tenant_id` para aislar tenants."""

    def __init__(
        self,
        redis: Any,
        *,
        prefix: str = "rag",
        idempotency_ttl: int = 86_400,
        in_progress_ttl: int = 120,
        history_ttl: int = 3_600,
        history_max_messages: int = 10,
        rate_window_seconds: int = 60,
    ) -> None:
        self._redis = redis
        self._prefix = prefix
        self._idem_ttl = idempotency_ttl
        self._in_progress_ttl = in_progress_ttl
        self._hist_ttl = history_ttl
        self._hist_max = history_max_messages
        self._window = rate_window_seconds

    def _key(self, kind: str, tenant_id: str, *parts: str) -> str:
        return ":".join([self._prefix, kind, tenant_id, *parts])

    # --- idempotencia -------------------------------------------------------------------
    async def claim_message(self, tenant_id: str, message_id: str) -> bool:
        """True solo la primera vez que se ve `message_id`.

        El claim nace `in_progress` con TTL corto: si el proceso muere a mitad, expira y el
        reintento del webhook puede reprocesar. Al terminar se promueve con `complete_message`.
        """
        key = self._key("msg", tenant_id, hash_identifier(message_id))
        return bool(await self._redis.set(key, "in_progress", nx=True, ex=self._in_progress_ttl))

    async def complete_message(self, tenant_id: str, message_id: str) -> None:
        """Marca el mensaje como procesado (o descartado a propósito) con el TTL completo."""
        key = self._key("msg", tenant_id, hash_identifier(message_id))
        await self._redis.set(key, "done", ex=self._idem_ttl)

    async def release_message(self, tenant_id: str, message_id: str) -> None:
        """Libera el claim para que un reintento del webhook pueda volver a procesarlo."""
        await self._redis.delete(self._key("msg", tenant_id, hash_identifier(message_id)))

    # --- historial ----------------------------------------------------------------------
    async def get_history(self, tenant_id: str, user_id: str) -> list[HistoryMessage]:
        if self._hist_max == 0:
            return []
        key = self._key("hist", tenant_id, hash_identifier(user_id))
        raw = await self._redis.lrange(key, 0, -1)
        messages = [HistoryMessage.model_validate_json(item) for item in raw]
        while messages and messages[0].role == "assistant":  # un recorte impar parte un par
            messages.pop(0)
        return messages

    async def append_history(
        self, tenant_id: str, user_id: str, messages: list[HistoryMessage]
    ) -> None:
        if self._hist_max == 0 or not messages:
            return
        key = self._key("hist", tenant_id, hash_identifier(user_id))
        pipe = self._redis.pipeline(transaction=True)
        pipe.rpush(key, *[m.model_dump_json() for m in messages])
        pipe.ltrim(key, -self._hist_max, -1)
        pipe.expire(key, self._hist_ttl)
        await pipe.execute()

    # --- rate limiting (ventana fija) ---------------------------------------------------
    async def _hit(self, key: str, limit: int) -> tuple[bool, int, int]:
        pipe = self._redis.pipeline(transaction=True)
        pipe.incr(key)
        pipe.expire(key, self._window, nx=True)
        pipe.ttl(key)
        count, _, ttl = await pipe.execute()
        return int(count) <= limit, max(limit - int(count), 0), max(int(ttl), 1)

    async def check_rate_limit(
        self, tenant_id: str, user_id: str, *, user_limit: int, tenant_limit: int
    ) -> RateLimitResult:
        """Cuenta una petición contra el límite por usuario y por tenant."""
        user_ok, user_left, user_ttl = await self._hit(
            self._key("rl-user", tenant_id, hash_identifier(user_id)), user_limit
        )
        if not user_ok:
            return RateLimitResult(
                allowed=False,
                scope="user",
                limit=user_limit,
                remaining=0,
                retry_after_seconds=user_ttl,
            )
        tenant_ok, tenant_left, tenant_ttl = await self._hit(
            self._key("rl-tenant", tenant_id), tenant_limit
        )
        if not tenant_ok:
            return RateLimitResult(
                allowed=False,
                scope="tenant",
                limit=tenant_limit,
                remaining=0,
                retry_after_seconds=tenant_ttl,
            )
        return RateLimitResult(allowed=True, limit=user_limit, remaining=user_left)

    # --- presupuesto diario -------------------------------------------------------------
    async def add_spend(self, day: str, usd: float) -> float:
        """Acumula gasto del día (INCRBYFLOAT) y devuelve el total."""
        key = f"{self._prefix}:budget:{day}"
        total = await self._redis.incrbyfloat(key, usd)
        await self._redis.expire(key, 3 * 86_400)
        return float(total)

    async def get_spend(self, day: str) -> float:
        value = await self._redis.get(f"{self._prefix}:budget:{day}")
        return float(value) if value is not None else 0.0

    async def mark_alert_sent(self, day: str) -> bool:
        """True solo la primera vez en el día (para alertar una sola vez al 80%)."""
        key = f"{self._prefix}:budget-alert:{day}"
        return bool(await self._redis.set(key, "1", nx=True, ex=2 * 86_400))
