"""Redacción determinista de PII y credenciales en la frontera (LLM externo, logs y trazas).

- Determinista: mismo texto -> misma salida; idempotente (los marcadores no vuelven a coincidir).
- Trazable: `RedactionResult.entities` registra categoría y posición, NUNCA el valor original.
- Cero falsos positivos conocidos sobre datos operativos:
  * IDs de pedido (`ORD-12345`, `PED-9981`) y códigos de aislamiento (`ALFA-SECRET-55`) quedan
    protegidos explícitamente.
  * Tarjetas solo con dígito verificador Luhn válido.
  * Teléfonos: se excluyen fechas (`2024-01-15`, `15.01.2024`, `20240115`), montos con
    separador de miles o moneda (`$1,250.00`, `12.500.000 pesos`) y números pegados a letras
    o guiones.
  * DNI español con letra de control válida; CURP/RFC con fecha válida; SSN con rangos válidos.
- Prioridad ante solapes: secreto > email > tarjeta > identificación > teléfono.
"""

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from src.schemas.pii import (
    PII_CATEGORIES,
    PII_MARKERS,
    PIICategory,
    RedactedEntity,
    RedactionResult,
)

_PRIORITY: dict[PIICategory, int] = {"secret": 5, "email": 4, "card": 3, "id": 2, "phone": 1}

# --- Protegidos: nunca se redactan -----------------------------------------------------------
# Prefijo alfabético en mayúsculas + segmentos + sufijo numérico: ORD-12345, PED-9981,
# ALFA-SECRET-55, BETA-SECRET-77.
_PROTECTED_RE = re.compile(r"(?<![\w-])[A-Z]{2,10}-(?:[A-Z]{2,12}-)*\d{2,12}(?![\w-])")

# --- Credenciales ----------------------------------------------------------------------------
_BEARER_RE = re.compile(r"\bBearer\s+([A-Za-z0-9\-._~+/]{8,}=*)", re.IGNORECASE)
_KEY_RES = (
    re.compile(r"(?<![\w-])sk[-_][A-Za-z0-9_-]{12,}"),  # OpenAI / Anthropic / Stripe
    re.compile(r"(?<![\w-])gsk_[A-Za-z0-9]{20,}"),  # Groq
    re.compile(r"(?<![\w-])AIza[0-9A-Za-z_-]{30,}"),  # Google
)

# --- Correo ----------------------------------------------------------------------------------
_EMAIL_RE = re.compile(
    r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"
)

# --- Tarjetas (validación Luhn obligatoria) --------------------------------------------------
_CARD_RE = re.compile(r"(?<![\w+.,-])(?:\d[ -]?){12,18}\d(?![\w-])")

# --- Identificaciones ------------------------------------------------------------------------
_DATE6 = r"\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
_CURP_RE = re.compile(rf"\b[A-Z][AEIOUX][A-Z]{{2}}{_DATE6}[HM][A-Z]{{5}}[A-Z0-9]\d\b")
_RFC_RE = re.compile(rf"\b[A-ZÑ&]{{3,4}}{_DATE6}[A-Z0-9]{{2}}[A0-9]\b")
_DNI_RE = re.compile(r"(?<![\w-])(\d{8})-?([A-Z])(?![\w-])")
_DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
_SSN_RE = re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])")
_LABELED_ID_RE = re.compile(
    r"\b(?:DNI|NIE|NIF|SSN|RUT|CPF|INE|CURP|RFC|pasaporte|passport|c[ée]dula)\b"
    r"\s*(?:n[º°o]\.?|n[uú]m(?:ero)?\.?|#)?\s*[:=]?\s*([A-Z0-9][A-Z0-9.\-]{3,22}[A-Z0-9])",
    re.IGNORECASE,
)

# --- Teléfonos -------------------------------------------------------------------------------
_PHONE_RE = re.compile(
    r"(?<![\w+\-/.,$€£])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d{2,4}"
    r"(?:[\s.-]?\d{2,4}){1,4}(?![\w/]|[.,]\d)"
)
_DATE_SHAPES = (
    re.compile(r"^\d{4}[-./]\d{1,2}[-./]\d{1,2}$"),
    re.compile(r"^\d{1,2}[-./]\d{1,2}[-./]\d{2,4}$"),
    re.compile(r"^(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$"),  # AAAAMMDD
)
_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")
_CURRENCY_BEFORE_RE = re.compile(r"(?:[$€£]|\b(?:usd|mxn|eur|cop|ars|clp|pen))\s*$", re.I)
_CURRENCY_AFTER_RE = re.compile(
    r"^\s*(?:[$€£]|(?:usd|mxn|eur|pesos?|euros?|d[oó]lares?|soles?)\b)", re.IGNORECASE
)


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    category: PIICategory


def luhn_valid(digits: str) -> bool:
    """Dígito verificador Luhn sobre una cadena SOLO de dígitos."""
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _whole(pattern: re.Pattern[str], category: PIICategory, text: str) -> Iterator[_Span]:
    for m in pattern.finditer(text):
        yield _Span(m.start(), m.end(), category)


def _secrets(text: str) -> Iterator[_Span]:
    for m in _BEARER_RE.finditer(text):
        yield _Span(m.start(1), m.end(1), "secret")
    for pattern in _KEY_RES:
        yield from _whole(pattern, "secret", text)


def _emails(text: str) -> Iterator[_Span]:
    yield from _whole(_EMAIL_RE, "email", text)


def _cards(text: str) -> Iterator[_Span]:
    for m in _CARD_RE.finditer(text):
        digits = _digits(m.group())
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            yield _Span(m.start(), m.end(), "card")


def _ids(text: str) -> Iterator[_Span]:
    yield from _whole(_CURP_RE, "id", text)
    yield from _whole(_RFC_RE, "id", text)
    yield from _whole(_SSN_RE, "id", text)
    for m in _DNI_RE.finditer(text):
        if _DNI_LETTERS[int(m.group(1)) % 23] == m.group(2):
            yield _Span(m.start(), m.end(), "id")
    for m in _LABELED_ID_RE.finditer(text):
        if sum(ch.isdigit() for ch in m.group(1)) >= 3:
            yield _Span(m.start(1), m.end(1), "id")


def _looks_like_amount(text: str, start: int, end: int, candidate: str) -> bool:
    if _THOUSANDS_RE.match(candidate):
        return True
    return bool(
        _CURRENCY_BEFORE_RE.search(text[max(0, start - 5) : start])
        or _CURRENCY_AFTER_RE.match(text[end : end + 10])
    )


def _phones(text: str) -> Iterator[_Span]:
    for m in _PHONE_RE.finditer(text):
        candidate = m.group()
        digits = _digits(candidate)
        international = candidate.startswith("+")
        if not 8 <= len(digits) <= 15:
            continue
        if not international:
            if any(shape.match(candidate) for shape in _DATE_SHAPES):
                continue
            if _looks_like_amount(text, m.start(), m.end(), candidate):
                continue
        yield _Span(m.start(), m.end(), "phone")


_DETECTORS: dict[PIICategory, Callable[[str], Iterable[_Span]]] = {
    "secret": _secrets,
    "email": _emails,
    "card": _cards,
    "id": _ids,
    "phone": _phones,
}


def _overlaps(span: _Span, taken: list[tuple[int, int]]) -> bool:
    return any(span.start < end and start < span.end for start, end in taken)


def redact_pii(
    text: str, *, categories: Iterable[PIICategory] = PII_CATEGORIES
) -> RedactionResult:
    """Sustituye cada entidad detectada por su marcador `[REDACTED_*]`.

    `categories` limita qué se redacta (p. ej. solo `("secret",)`). Los IDs de pedido y códigos
    de aislamiento nunca se tocan.
    """
    if not text:
        return RedactionResult(text=text)
    wanted = set(categories)
    protected = [(m.start(), m.end()) for m in _PROTECTED_RE.finditer(text)]
    candidates = [
        span
        for category, detector in _DETECTORS.items()
        if category in wanted
        for span in detector(text)
    ]
    candidates.sort(key=lambda s: (-_PRIORITY[s.category], s.start, -(s.end - s.start)))
    accepted: list[_Span] = []
    taken = list(protected)
    for span in candidates:
        if not _overlaps(span, taken):
            accepted.append(span)
            taken.append((span.start, span.end))
    if not accepted:
        return RedactionResult(text=text)
    accepted.sort(key=lambda s: s.start)
    parts: list[str] = []
    cursor = 0
    for span in accepted:
        parts.append(text[cursor : span.start])
        parts.append(PII_MARKERS[span.category])
        cursor = span.end
    parts.append(text[cursor:])
    return RedactionResult(
        text="".join(parts),
        entities=[RedactedEntity(category=s.category, start=s.start, end=s.end) for s in accepted],
    )


def redact_for_llm(text: str, *, enabled: bool) -> RedactionResult:
    """Frontera hacia LLM externos: PII completa si `enabled`; las credenciales SIEMPRE."""
    return redact_pii(text) if enabled else redact_pii(text, categories=("secret",))
