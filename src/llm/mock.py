"""Proveedor determinista sin red para pruebas y desarrollo local (prohibido en producción).

Guion opcional por método: cada llamada consume el siguiente elemento; un `Exception` se lanza
tal cual. Sin guion, `complete` devuelve `default_text` y `generate_with_tools` responde texto.
Registra cada llamada (modelo, límites) para que los tests verifiquen el contrato.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel

from src.llm.base import Effort, RawCompletion
from src.llm.errors import LLMEmptyError
from src.llm.structured import generate_structured_via_text, require_limits, validate_tool_calls
from src.llm.types import StructuredResult, ToolCallResult, ToolSpec

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class MockCall:
    method: str
    model: str
    max_tokens: int
    timeout_seconds: float
    tools: tuple[str, ...] = ()


@dataclass
class MockProvider:
    completions: list[RawCompletion | str | Exception] = field(default_factory=list)
    tool_results: list[ToolCallResult | Exception] = field(default_factory=list)
    default_text: str = "{}"
    provider_name: str = "mock"
    calls: list[MockCall] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.provider_name

    async def aclose(self) -> None:
        return None

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        timeout_seconds: float,
        effort: Effort,
    ) -> RawCompletion:
        require_limits(max_tokens, timeout_seconds)
        self.calls.append(MockCall("complete", model, max_tokens, timeout_seconds))
        item = self.completions.pop(0) if self.completions else self.default_text
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return RawCompletion(item, _count(system) + _count(user), _count(item))
        return item

    async def generate_structured(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int,
        timeout_seconds: float,
    ) -> StructuredResult[T]:
        return await generate_structured_via_text(
            self,
            self.provider_name,
            model=model,
            system=system,
            user=user,
            schema=schema,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )

    async def generate_with_tools(
        self,
        *,
        model: str,
        system: str,
        user: str,
        tools: Sequence[ToolSpec],
        max_tokens: int,
        timeout_seconds: float,
    ) -> ToolCallResult:
        require_limits(max_tokens, timeout_seconds)
        self.calls.append(
            MockCall(
                "generate_with_tools",
                model,
                max_tokens,
                timeout_seconds,
                tuple(t.name for t in tools),
            )
        )
        if not self.tool_results:
            return ToolCallResult(
                text=self.default_text, input_tokens=_count(system) + _count(user), output_tokens=1
            )
        item = self.tool_results.pop(0)
        if isinstance(item, Exception):
            raise item
        # Mismo contrato que los adaptadores reales: herramienta ofrecida y esquema respetado.
        validate_tool_calls(
            item.tool_calls,
            tools,
            provider=self.provider_name,
            input_tokens=item.input_tokens,
            output_tokens=item.output_tokens,
        )
        if item.text is None and not item.tool_calls:
            raise LLMEmptyError("sin texto ni herramientas [mock]", item.input_tokens, 0)
        return item


def _count(text: str) -> int:
    """Conteo determinista aproximado (palabras), suficiente para costo/telemetría en tests."""
    return len(text.split())
