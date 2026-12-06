"""Webhook de WhatsApp: verificación de firma HMAC, límites de tamaño y encolado."""

import hashlib
import hmac
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import ValidationError

from src.agents.conversation import MessageProcessor
from src.api.runner import BackgroundRunner
from src.config import Settings
from src.observability.logging import get_logger
from src.observability.tracing import stage
from src.schemas.whatsapp import InboundMessage, WaWebhookPayload

logger = get_logger("whatsapp_rag_bot.webhook")
router = APIRouter()


@dataclass
class Container:
    settings: Settings
    processor: MessageProcessor
    runner: BackgroundRunner = field(default_factory=BackgroundRunner)
    readiness_check: Callable[[], Awaitable[dict[str, bool]]] | None = None


def compute_signature(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    if not secret or not header:
        return False
    expected = compute_signature(secret, body).encode()
    return hmac.compare_digest(expected, header.strip().encode("utf-8", "replace"))


def extract_messages(payload: WaWebhookPayload, tenants: dict[str, str]) -> list[InboundMessage]:
    inbound: list[InboundMessage] = []
    for entry in payload.entry:
        for change in entry.changes:
            phone_number_id = change.value.metadata.phone_number_id
            tenant_id = tenants.get(phone_number_id)
            if tenant_id is None:
                if change.value.messages:
                    logger.warning("unknown_phone_number_id")
                continue
            for msg in change.value.messages:
                if msg.type != "text" or msg.text is None:
                    logger.info("ignored_message_type", extra={"message_type": msg.type})
                    continue
                inbound.append(
                    InboundMessage(
                        tenant_id=tenant_id,
                        phone_number_id=phone_number_id,
                        user_id=msg.from_,
                        message_id=msg.id,
                        text=msg.text.body,
                    )
                )
    return inbound


async def _process_all(
    processor: MessageProcessor, messages: list[InboundMessage], request_id: str
) -> None:
    for message in messages:
        await processor.process(message, request_id)


async def _read_capped(request: Request, limit: int) -> bytes | None:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        return None
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            return None
    return bytes(body)


@router.get("/webhook")
async def verify_webhook(
    request: Request,
    mode: str | None = Query(default=None, alias="hub.mode"),
    token: str | None = Query(default=None, alias="hub.verify_token"),
    challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    container: Container | None = request.app.state.container
    expected = container.settings.whatsapp_verify_token.get_secret_value() if container else ""
    if (
        mode == "subscribe"
        and challenge is not None
        and token is not None
        and expected
        and hmac.compare_digest(token.encode("utf-8", "replace"), expected.encode())
    ):
        return PlainTextResponse(challenge)
    return Response(status_code=403)


@router.post("/webhook")
async def receive_webhook(request: Request) -> Response:
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    with stage("webhook", request_id=request_id) as span:
        response = await _handle_webhook(request, request_id)
        span.set("http_status", response.status_code)
        return response


async def _handle_webhook(request: Request, request_id: str) -> Response:
    headers = {"X-Request-ID": request_id}
    container: Container | None = request.app.state.container
    if container is None:
        return JSONResponse({"detail": "webhook no configurado"}, 503, headers)
    settings = container.settings

    body = await _read_capped(request, settings.webhook_max_body_bytes)
    if body is None:
        logger.warning("payload_too_large", extra={"request_id": request_id})
        return JSONResponse({"detail": "payload demasiado grande"}, 413, headers)

    secret = settings.whatsapp_app_secret.get_secret_value()
    if not verify_signature(secret, body, request.headers.get("x-hub-signature-256")):
        logger.warning("invalid_signature", extra={"request_id": request_id})
        return JSONResponse({"detail": "firma inválida"}, 401, headers)

    try:
        payload = WaWebhookPayload.model_validate_json(body)
        messages = extract_messages(payload, settings.tenant_by_phone_number_id)
    except ValidationError:
        logger.warning("invalid_payload", extra={"request_id": request_id})
        return JSONResponse({"detail": "payload inválido"}, 400, headers)

    if messages and not container.runner.submit(
        lambda: _process_all(container.processor, messages, request_id)
    ):
        logger.warning("webhook_saturated", extra={"request_id": request_id})
        # 503: Meta reintenta el webhook; nada se pierde en silencio.
        return JSONResponse({"detail": "servidor saturado"}, 503, {**headers, "Retry-After": "5"})
    return JSONResponse({"status": "accepted", "messages": len(messages)}, 200, headers)
