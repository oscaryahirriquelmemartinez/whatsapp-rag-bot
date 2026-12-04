"""Envío de mensajes por WhatsApp Cloud API."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Protocol

import httpx

from src.tools.http import send_with_retry


class WhatsAppSender(Protocol):
    async def send_text(self, phone_number_id: str, to: str, body: str) -> None: ...


class HttpWhatsAppSender:
    def __init__(
        self,
        base_url: str,
        access_token: str,
        *,
        timeout_seconds: float = 10.0,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = client or httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(timeout_seconds)
        )
        self._headers = {"Authorization": f"Bearer {access_token}"}
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._client.aclose()

    async def send_text(self, phone_number_id: str, to: str, body: str) -> None:
        response = await send_with_retry(
            self._client,
            "POST",
            f"/{phone_number_id}/messages",
            headers=self._headers,
            json={
                "messaging_product": "whatsapp",
                "to": to,
                "type": "text",
                "text": {"body": body[:4096]},
            },
            sleep=self._sleep,
        )
        response.raise_for_status()


class StubWhatsAppSender:
    """Registra los mensajes enviados (tests)."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []

    async def send_text(self, phone_number_id: str, to: str, body: str) -> None:
        self.sent.append((phone_number_id, to, body))
