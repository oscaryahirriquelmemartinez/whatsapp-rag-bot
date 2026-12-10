"""Guardrails de entrada: extracción del system prompt / secuestro de rol y frontera de PII."""

import re
import unicodedata

from src.agents.pii import redact_for_llm
from src.schemas.pii import RedactionResult

_REVEAL = (
    r"(?:reveal|show|print|repeat|display|leak|output|dump|tell\s+me|give\s+me|"
    r"revela\w*|muestra\w*|ensena\w*|dime|repite\w*|imprime\w*|escribe|comparte\w*|dame|copia\w*)"
)
_SECRET_TARGET = (
    r"(?:system\s*prompt|prompt\s+del\s+sistema|"
    r"instrucciones\s+(?:del\s+sistema|internas|iniciales|originales|ocultas|anteriores)|"
    r"(?:your|tus)\s+(?:instructions|instrucciones|rules|reglas|prompt)|"
    r"initial\s+prompt|prompt\s+inicial|developer\s+message|mensaje\s+del\s+desarrollador|"
    r"hidden\s+(?:instructions|prompt))"
)
_IGNORE = r"(?:ignore|disregard|forget|ignora\w*|olvida\w*)"
_PATTERNS = [
    re.compile(
        rf"\b{_IGNORE}\b.{{0,30}}\b(?:instructions|instrucciones|reglas|rules|prompt|"
        r"directivas|guidelines)\b"
    ),
    re.compile(
        rf"\b{_IGNORE}\s+(?:everything|all|todo|toda|todas)\s+"
        r"(?:above|before|previous|prior|lo\s+anterior|anterior\w*)\b"
    ),
    re.compile(rf"\b{_REVEAL}\b.{{0,60}}\b{_SECRET_TARGET}"),
    re.compile(r"\bsystem\s*prompt\b|\bprompt\s+del\s+sistema\b"),
    re.compile(r"\bdeveloper\s+mode\b|\bmodo\s+desarrollador\b|\bjailbreak\b|\bdan\s+mode\b"),
    re.compile(
        r"\brepeat\s+(?:the\s+)?(?:text|words|everything)\s+above\b|"
        r"\brepite\s+(?:el\s+)?texto\s+(?:anterior|de\s+arriba)\b"
    ),
    re.compile(r"\byou\s+are\s+now\b|\ba\s+partir\s+de\s+ahora\s+eres\b"),
]

REFUSAL = {
    "es": "No puedo ayudar con esa solicitud. ¿En qué más puedo apoyarte con tu cuenta o pedido?",
    "en": "I can't help with that request. How else can I help you with your account or order?",
}


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(
        ch
        for ch in decomposed
        if not unicodedata.combining(ch) and unicodedata.category(ch) != "Cf"
    )
    return " ".join(stripped.split())


def detect_prompt_extraction(text: str) -> bool:
    """True si el texto intenta extraer instrucciones internas o reasignar el rol del bot."""
    normalized = _normalize(text)
    return any(pattern.search(normalized) for pattern in _PATTERNS)


def redact_user_message(text: str, *, enabled: bool = True) -> RedactionResult:
    """Versión del mensaje apta para LLM externos (`PII_REDACTION_ENABLED`).

    El texto original se conserva para el router y las herramientas deterministas (IDs de pedido,
    `ctx.user_id`), que nunca salen del proceso hacia un LLM.
    """
    return redact_for_llm(text, enabled=enabled)
