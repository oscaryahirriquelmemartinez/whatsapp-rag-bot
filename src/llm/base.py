"""Protocols agnósticos de proveedor.

- `LLMBackend`: generación de texto (lo único que necesita `LLMGateway`). Contrato histórico.
- `LLMProvider`: adaptador completo = texto + salida estructurada (Pydantic v2) + tool-calling.
- `LLMCompleter`: lo que consumen agente, planificador y juez (`LLMGateway` o un doble offline).

`max_tokens` y `timeout_seconds` son keyword-only y SIN default: obligatorios en cada llamada.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

from src.llm.types import StructuredResult, ToolCallResult, ToolSpec
from src.schemas.agent import LLMUsage

Effort = Literal["low", "medium", "high"]

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class RawCompletion:
    text: str
    input_tokens: int
    output_tokens: int


class LLMBackend(Protocol):
    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        timeout_seconds: float,
        effort: Effort,
    ) -> RawCompletion: ...


class LLMProvider(LLMBackend, Protocol):
    """Adaptador concreto de un proveedor. Sin reintentos propios: los gobierna `LLMGateway`."""

    @property
    def name(self) -> str: ...

    async def generate_structured(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int,
        timeout_seconds: float,
    ) -> StructuredResult[T]: ...

    async def generate_with_tools(
        self,
        *,
        model: str,
        system: str,
        user: str,
        tools: Sequence[ToolSpec],
        max_tokens: int,
        timeout_seconds: float,
    ) -> ToolCallResult: ...


class LLMCompleter(Protocol):
    """Lo que necesitan agente, planificador y juez: LLMGateway o un doble offline."""

    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]: ...
