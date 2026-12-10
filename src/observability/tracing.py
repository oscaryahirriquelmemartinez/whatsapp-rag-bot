"""Trazas OpenTelemetry por etapa del turno, con atributos saneados (cero PII en claro).

El proveedor es propio (no global): en tests se reconfigura con un exporter en memoria y en
producción se usa OTLP (Langfuse y otros backends compatibles vía OTEL_EXPORTER_OTLP_*).
"""

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Literal

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from src.observability.context import current_context
from src.observability.logging import is_sensitive_key, mask_pii
from src.schemas.pii import PII_CATEGORIES, PIICategory

AttrValue = str | int | float | bool

_provider: TracerProvider | None = None

STAGES = (
    "webhook",
    "guardrails",
    "memory",
    "embeddings",
    "retrieval",
    "rerank",
    "router",
    "tool_call",
    "llm",
    "whatsapp_send",
)


def configure_tracing(
    *,
    exporter: SpanExporter | None = None,
    kind: Literal["none", "otlp"] = "none",
    service_name: str = "whatsapp-rag-bot",
) -> TracerProvider | None:
    """Configura el proveedor. `exporter` explícito (tests) tiene prioridad sobre `kind`."""
    global _provider
    shutdown_tracing()
    if exporter is None and kind == "none":
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    _provider = provider
    return provider


def shutdown_tracing() -> None:
    global _provider
    if _provider is not None:
        _provider.shutdown()
        _provider = None


def _tracer() -> trace.Tracer:
    if _provider is not None:
        return _provider.get_tracer("whatsapp_rag_bot")
    return trace.NoOpTracer()


def _safe(value: object) -> AttrValue | None:
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return mask_pii(value)[:256]
    return None


class Stage:
    """Envoltorio de un span: todo atributo pasa por saneamiento antes de salir del proceso."""

    def __init__(self, span: Span) -> None:
        self._span = span

    def set(self, key: str, value: object) -> None:
        if is_sensitive_key(key, value):
            return
        safe = _safe(value)
        if safe is not None:
            self._span.set_attribute(key, safe)


@contextmanager
def stage(name: str, **attrs: object) -> Iterator[Stage]:
    """Span `rag.<name>` con request_id/tenant_id/user_hash y latencia en ms."""
    started = time.perf_counter()
    with _tracer().start_as_current_span(
        f"rag.{name}",
        kind=SpanKind.INTERNAL,
        record_exception=False,  # los mensajes de excepción pueden contener PII
        set_status_on_exception=False,
    ) as span:
        wrapper = Stage(span)
        ctx = current_context()
        if ctx is not None:
            wrapper.set("request_id", ctx.request_id)
            wrapper.set("tenant_id", ctx.tenant_id)
            wrapper.set("user_hash", ctx.user_hash)
        wrapper.set("stage", name)
        for key, value in attrs.items():
            wrapper.set(key, value)
        try:
            yield wrapper
        except BaseException as exc:
            span.set_status(Status(StatusCode.ERROR))
            wrapper.set("error_type", type(exc).__name__)
            raise
        finally:
            wrapper.set("latency_ms", round((time.perf_counter() - started) * 1000, 3))


def record_redaction(span: Stage, counts: Mapping[PIICategory, int]) -> None:
    """Registra conteo y categorías de PII redactada (nunca los valores originales)."""
    present = [c for c in PII_CATEGORIES if counts.get(c, 0) > 0]
    span.set("pii_redacted_total", sum(counts.get(c, 0) for c in PII_CATEGORIES))
    span.set("pii_categories", ",".join(present))
    for category in present:
        span.set(f"pii_count_{category}", counts[category])
