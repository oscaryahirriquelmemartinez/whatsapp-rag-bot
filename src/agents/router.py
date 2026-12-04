"""Enrutador ligero determinista (reglas + salida estructurada Pydantic v2).

Es el primer escalón: la mayoría de los turnos se resuelven sin activar el bucle de herramientas.
"""

import re
import unicodedata
from typing import Protocol

from src.agents.rag import detect_language
from src.schemas.tools import Route, RouteDecision, RouteParams

_ORDER_LABELED = re.compile(
    r"(?:pedido|orden|order|compra|purchase|#)\s*#?\s*(?:no\.?|num\w*|number)?\s*"
    r"([a-z0-9][a-z0-9-]{2,31})",
    re.IGNORECASE,
)
_ORDER_BARE = re.compile(r"\b([a-z]{1,5}-?\d{3,12})\b", re.IGNORECASE)

_INTENTS: dict[str, re.Pattern[str]] = {
    "cancel_order": re.compile(
        r"\b(?:cancel\w*|anul\w*|elimin\w*|borr\w*|delete|remove)\b.{0,40}"
        r"\b(?:pedido|orden|order|compra|purchase)\b"
    ),
    "high_impact": re.compile(
        r"\b(?:elimin\w*|borr\w*|delete|remove|cambi\w*|modific\w*|change|update)\b.{0,30}"
        r"\b(?:cuenta|account|permisos?|permissions?|contrasena|password|correo|email|datos)\b"
    ),
    "business_hours": re.compile(
        r"\bhorarios?\b|\bhoras? de atencion\b|\ba que hora\b.{0,20}\b(?:abren|cierran|atienden)\b|"
        r"\b(?:business|opening|office) hours\b|\bare you open\b|"
        r"\bwhat time\b.{0,25}\b(?:open|close)\b|"
        r"\batienden\b.{0,15}\b(?:hoy|sabado|domingo|fines? de semana)\b"
    ),
    "crm_lookup": re.compile(
        r"\b(?:estado|status|seguimiento|rastre\w*|track\w*|donde esta)\b.{0,25}"
        r"\b(?:pedido|orden|order|envio|compra)\b|"
        r"\b(?:mis datos|mi cuenta|mi perfil|my account|my details|my profile)\b"
    ),
    "human_handoff": re.compile(
        r"\b(?:hablar|comunic\w*|pasame|conectame|quiero|necesito|speak|talk|need|want)\b.{0,30}"
        r"\b(?:agente|humano|persona|asesor|representante|human|agent|person|representative)\b"
    ),
}
_ROUTES: dict[str, Route] = {
    "cancel_order": "cancel_order",
    "high_impact": "human_handoff",  # cambios de datos/permisos: nunca automáticos
    "business_hours": "business_hours",
    "crm_lookup": "crm_lookup",
    "human_handoff": "human_handoff",
}


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def extract_order_id(text: str) -> str | None:
    """Extrae el número de pedido (con etiqueta o con forma `ABC-1234`)."""
    for pattern in (_ORDER_LABELED, _ORDER_BARE):
        for match in pattern.finditer(text):
            candidate: str = match.group(1)
            if any(ch.isdigit() for ch in candidate):
                return candidate.upper()
    return None


class Router(Protocol):
    def route(self, text: str) -> RouteDecision: ...


class RuleRouter:
    def __init__(self, *, agentic_enabled: bool = False) -> None:
        self._agentic = agentic_enabled

    def route(self, text: str) -> RouteDecision:
        folded = _fold(text)
        language = detect_language(text)
        intents = [name for name, pattern in _INTENTS.items() if pattern.search(folded)]
        if "cancel_order" in intents:  # "cancelar mi pedido" no es además un cambio de datos
            intents = [i for i in intents if i != "high_impact"]
        if not intents:
            return RouteDecision(route="rag", confidence=0.5, language=language)

        params = RouteParams(
            order_id=extract_order_id(text) if "cancel_order" in intents else None
        )
        if self._agentic and len(intents) >= 2:
            return RouteDecision(
                route="agentic", confidence=0.7, language=language, params=params, intents=intents
            )
        return RouteDecision(
            route=_ROUTES[intents[0] if "cancel_order" not in intents else "cancel_order"],
            confidence=0.9,
            language=language,
            params=params,
            intents=intents,
        )
