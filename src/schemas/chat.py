"""Contratos Pydantic v2 para las decisiones del RAG y el handoff a humanos."""

import re
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIDENCE_THRESHOLD = 0.78

LEGAL_DISCLAIMERS: dict[str, str] = {
    "es": "Esta información no constituye asesoría legal.",
    "en": "This information does not constitute legal advice.",
}


class HandoffData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nombre: str | None = None
    correo: str | None = None
    nombre_de_la_agencia: str | None = None
    manager: str | None = None
    numero_de_pedido: str | None = None

    @property
    def missing_fields(self) -> list[str]:
        """Campos del handoff que aún no tienen valor."""
        return [
            name
            for name in type(self).model_fields
            if not (getattr(self, name) or "").strip()
        ]


class RAGDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["answer", "handoff"]
    language: Literal["es", "en"]
    confidence: float = Field(ge=0.0, le=1.0)
    user_angry: bool = False
    monetization_inferred: bool = False
    exact_citation: str | None = None
    legal_topic: bool = False
    answer: str | None = None
    handoff_reason: str | None = None

    @model_validator(mode="after")
    def _enforce_policies(self) -> "RAGDecision":
        reason: str | None = None
        if self.confidence < CONFIDENCE_THRESHOLD:
            reason = "low_confidence"
        elif self.user_angry:
            reason = "angry_user"
        elif self.monetization_inferred and not (self.exact_citation or "").strip():
            reason = "unsupported_monetization_inference"

        if reason is not None:
            self.action = "handoff"
            if not self.handoff_reason:
                self.handoff_reason = reason

        if self.action == "handoff":
            if not self.handoff_reason:
                raise ValueError("handoff_reason es obligatorio cuando action='handoff'")
            return self

        if not (self.answer or "").strip():
            raise ValueError("answer es obligatorio cuando action='answer'")
        if self.legal_topic:
            disclaimer = LEGAL_DISCLAIMERS[self.language]
            if disclaimer.lower() not in (self.answer or "").lower():
                raise ValueError(f"Tema legal: la respuesta debe incluir '{disclaimer}'")
        return self


class DisallowedURLError(ValueError):
    def __init__(self, blocked: list[str]) -> None:
        super().__init__(f"URLs no autorizadas: {', '.join(blocked)}")
        self.blocked = blocked


_BARE_URL_RE = re.compile(
    r"(?:[a-z][a-z0-9+.-]*://|(?:javascript|data|file|vbscript|blob|about|ftp|mailto|tel):|www\.)"
    r"[^\s<>\"'\]\)]+",
    re.IGNORECASE,
)
_MARKDOWN_LINK_RE = re.compile(r"\]\(\s*<?([^)\s>]+)")
_ALLOWED_SCHEMES = frozenset({"http", "https"})


def _extract_urls(text: str) -> list[str]:
    found = [m.group(1) for m in _MARKDOWN_LINK_RE.finditer(text)]
    found += [m.group(0) for m in _BARE_URL_RE.finditer(text)]
    return list(dict.fromkeys(u.rstrip(".,;:!?") for u in found))


def _is_allowed(raw: str, allowed: set[str]) -> bool:
    url = f"http://{raw}" if raw.lower().startswith("www.") else raw
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    return any(host == d or host.endswith(f".{d}") for d in allowed if host)


def validate_output_urls(text: str, allowed_domains: frozenset[str] | set[str]) -> str:
    """Devuelve `text` si todas sus URLs están en la whitelist; si no, lanza DisallowedURLError."""
    allowed = {d.lower().strip().lstrip(".") for d in allowed_domains if d.strip()}
    blocked = [u for u in _extract_urls(text) if not _is_allowed(u, allowed)]
    if blocked:
        raise DisallowedURLError(blocked)
    return text
