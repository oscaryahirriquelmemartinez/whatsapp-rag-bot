"""Dobles deterministas para evaluar offline (sin red ni costo)."""

import html
import json
import re

from src.agents.tool_loop import LoopState
from src.retrieval.embeddings import _tokens
from src.schemas.agent import LLMUsage
from src.schemas.tools import PlannerStep

_STOP = frozenset(
    "el la los las un una unos unas de del al y o en con por para que es son se su sus mi tu "
    "como cual cuales cuanto donde cuando me te lo le les si no hay ser esta este estos estas "
    "the a an of and or in on to for with is are was be it its my your what how which who do "
    "does can i you we they this that these those there about from at by as tell please "
    "necesito saber puedes decir quiero favor informacion oficial".split()
)


def stem(token: str) -> str:
    """Stemmer mínimo y simétrico (plural/singular) para comparar términos."""
    if token.endswith("s") and len(token) > 3:
        token = token[:-1]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def content_terms(text: str) -> set[str]:
    return {stem(t) for t in _tokens(text) if t not in _STOP}


class ExtractiveGateway:
    """LLM offline: responde con la oración del contexto que mejor cubre la pregunta.

    Se abstiene (handoff) si ninguna oración cubre al menos 2 términos y la mitad de la pregunta.
    """

    def __init__(self) -> None:
        self.calls = 0

    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]:
        self.calls += 1
        question_match = re.search(r"<user_message>(.*?)</user_message>", user, re.DOTALL)
        lang_match = re.search(r"<language>(es|en)</language>", user)
        language = lang_match.group(1) if lang_match else "es"
        question = html.unescape(question_match.group(1)) if question_match else ""
        wanted = content_terms(question)
        best, best_overlap = "", 0
        for block in re.findall(r"<document_data[^>]*>(.*?)</document_data>", user, re.DOTALL):
            for sentence in re.split(r"(?<=[.!?])\s+", html.unescape(block).strip()):
                overlap = len(wanted & content_terms(sentence))
                if overlap > best_overlap:
                    best, best_overlap = sentence.strip(), overlap
        supported = best_overlap >= 2 and best_overlap >= len(wanted) / 2
        decision = {
            "action": "answer" if supported else "handoff",
            "language": language,
            "confidence": 0.92 if supported else 0.3,
            "user_angry": False,
            "monetization_inferred": False,
            "exact_citation": None,
            "legal_topic": False,
            "answer": best if supported else None,
            "handoff_reason": None if supported else "no_support_in_context",
        }
        usage = LLMUsage(model="extractive-offline", input_tokens=0, output_tokens=0, cost_usd=0.0)
        return json.dumps(decision, ensure_ascii=False), usage


class LoopingPlanner:
    """Planificador defectuoso que nunca termina: sirve para probar el corte por pasos."""

    def __init__(self) -> None:
        self.calls = 0

    async def next_step(self, state: LoopState, budget_seconds: float) -> PlannerStep:
        self.calls += 1
        return PlannerStep(kind="tool", tool="check_business_hours", args={})
