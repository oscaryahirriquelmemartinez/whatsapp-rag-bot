"""Ejecución en segundo plano acotada: referencias retenidas, semáforo y drenado limpio."""

import asyncio
from collections.abc import Awaitable, Callable

from src.observability.logging import get_logger

logger = get_logger("whatsapp_rag_bot.runner")


class BackgroundRunner:
    def __init__(self, max_concurrency: int = 8, max_pending: int = 200) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_pending = max_pending
        self._tasks: set[asyncio.Task[None]] = set()  # referencia fuerte: no se recolectan

    @property
    def pending(self) -> int:
        return len(self._tasks)

    def submit(self, factory: Callable[[], Awaitable[None]]) -> bool:
        """Encola el trabajo. False si hay demasiado pendiente (el caller responde 503)."""
        if len(self._tasks) >= self._max_pending:
            return False
        task = asyncio.create_task(self._run(factory))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def _run(self, factory: Callable[[], Awaitable[None]]) -> None:
        try:
            async with self._semaphore:
                await factory()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # nunca silenciar: el fallo queda en el log
            logger.error("background_task_failed", extra={"error_type": type(exc).__name__})

    async def drain(self, grace_seconds: float | None = None) -> int:
        """Espera las tareas en vuelo y cancela las que excedan `grace_seconds`."""
        tasks = list(self._tasks)
        if not tasks:
            return 0
        _, pending = await asyncio.wait(tasks, timeout=grace_seconds)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            logger.warning("background_tasks_cancelled", extra={"count": len(pending)})
        return len(pending)
