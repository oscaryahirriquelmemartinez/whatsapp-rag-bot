"""Contratos Pydantic v2 para las decisiones del RAG y el handoff a humanos."""

import re
import unicodedata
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


_ALLOWED_SCHEMES = frozenset({"http", "https"})
_TRAILING_PUNCTUATION = ".,;:!?\"'"
# TLD reales comunes o de riesgo. Un dominio sin esquema solo se trata como enlace si su TLD
# está aquí, empieza con `xn--` (punycode) o no es ASCII (IDN). Así `Hola.Gracias`, `p.ej.`,
# `EE.UU.` o `guia.pdf` no se confunden con dominios.
_COMMON_TLDS = frozenset(
    (
        "com net org edu gov mil int io co ai app dev xyz info biz me tv gg to cc ly gl re sh vc "
        "ws "
        "shop store online site tech cloud link click top pro live news blog "
        "mx es us uk ca br ar cl pe ec uy py bo ve cr pa do gt hn sv ni de fr it nl ru cn jp kr "
        "in au ch se pt pl tr id vn ph za md"
    ).split()
)
_SCHEME_RE = re.compile(r"^([a-z][a-z0-9+.-]*):(?!\d)", re.IGNORECASE)
_MARKDOWN_LINK_RE = re.compile(r"\]\(\s*<?([^)\s>]+)")
# Cualquier `esquema://`, o esquemas conocidos (incluso malformados: `https:evil.com`).
_SCHEME_URL_RE = re.compile(
    r"(?<![\w+.-])(?:[a-z][a-z0-9+.-]*://"
    r"|(?:https?|javascript|data|file|vbscript|blob|about|ftp|mailto|tel|wss?):)"
    r"[^\s<>\"'\])]+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
# Dominios sin esquema que WhatsApp auto-enlaza (`evil.com/login`, `bit.ly/abc`).
_BARE_DOMAIN_RE = re.compile(
    r"(?<![\w@-])"
    r"(?:[^\W_](?:(?:[^\W_]|-){0,61}[^\W_])?\.)+(?:xn--[a-z0-9-]{2,59}|[^\W\d_]{2,24})(?![\w@-])"
    r"(?::\d{1,5})?(?:[/?#][^\s<>\"'\])]*)?",
    re.IGNORECASE,
)
_HOST_RE = re.compile(r"[a-z0-9.-]+")


def _take(pattern: re.Pattern[str], text: str, group: int) -> tuple[list[str], str]:
    """Devuelve las coincidencias y el texto con esos tramos reemplazados por espacios."""
    found: list[str] = []
    chars = list(text)
    for match in pattern.finditer(text):
        found.append(match.group(group))
        start, end = match.span(group)
        chars[start:end] = " " * (end - start)
    return found, "".join(chars)


def _is_link_like(candidate: str) -> bool:
    """¿Un dominio sin esquema debe validarse como enlace? Filtra frases y abreviaturas."""
    if "\\" in candidate or "@" in candidate:
        return True  # backslash o credenciales: siempre validación estricta
    host = unicodedata.normalize("NFKC", re.split(r"[/:?#]", candidate, maxsplit=1)[0]).lower()
    if host.startswith("www."):
        return True
    tld = host.rsplit(".", 1)[-1]
    return tld in _COMMON_TLDS or tld.startswith("xn--") or not tld.isascii()


def _extract_urls(text: str) -> list[str]:
    candidates: list[str] = []
    for pattern, group in ((_MARKDOWN_LINK_RE, 1), (_SCHEME_URL_RE, 0)):
        found, text = _take(pattern, text, group)
        candidates += found
    _, text = _take(_EMAIL_RE, text, 0)  # los correos no son enlaces
    bare, _ = _take(_BARE_DOMAIN_RE, text, 0)
    for item in bare:
        trimmed = item.rstrip(_TRAILING_PUNCTUATION)
        if _is_link_like(trimmed):
            candidates.append(trimmed)
    cleaned = (c.rstrip(_TRAILING_PUNCTUATION) for c in candidates)
    return list(dict.fromkeys(c for c in cleaned if c))


def _is_allowed(raw: str, allowed: set[str]) -> bool:
    if "\\" in raw:
        return False
    scheme = _SCHEME_RE.match(raw)
    if scheme is None:
        url = f"http://{raw}"  # dominio sin esquema
    elif scheme.group(1).lower() in _ALLOWED_SCHEMES and raw[scheme.end() :].startswith("//"):
        url = raw
    else:
        return False  # esquema no http(s) o malformado (`https:evil.com`)
    try:
        parsed = urlparse(url)
        _ = parsed.port
        hostname = parsed.hostname
    except ValueError:
        return False
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        return False
    if not hostname:
        return False
    try:
        host = hostname.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return False
    if not _HOST_RE.fullmatch(host) or host.startswith(".") or host.endswith(".") or ".." in host:
        return False
    return any(host == d or host.endswith(f".{d}") for d in allowed)


def validate_output_urls(text: str, allowed_domains: frozenset[str] | set[str]) -> str:
    """Devuelve `text` si todas sus URLs están en la whitelist; si no, lanza DisallowedURLError."""
    allowed: set[str] = set()
    for domain in allowed_domains:
        cleaned = domain.strip().lstrip(".").lower()
        if cleaned:
            allowed.add(cleaned.encode("idna").decode("ascii"))
    blocked = [u for u in _extract_urls(text) if not _is_allowed(u, allowed)]
    if blocked:
        raise DisallowedURLError(blocked)
    return text
