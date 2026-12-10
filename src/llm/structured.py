"""Utilidades compartidas por todos los adaptadores (una sola implementación, mismo contrato).

- `require_limits`: `max_tokens` y `timeout_seconds` explícitos y positivos en cada llamada.
- `generate_structured_via_text`: salida estructurada validada con Pydantic v2 sobre `complete()`.
- `validate_tool_calls`: cada llamada debe nombrar una herramienta ofrecida y respetar su esquema.
- `parse_retry_after`: lectura defensiva de `Retry-After`.

Cualquier fallo de forma se normaliza a `ProviderSchemaError` (con los tokens ya facturados).
"""

import json
from collections.abc import Mapping, Sequence
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.llm.base import LLMBackend, RawCompletion
from src.llm.errors import ProviderSchemaError
from src.llm.types import StructuredResult, ToolCall, ToolSpec

T = TypeVar("T", bound=BaseModel)

STRUCTURED_INSTRUCTION = (
    "\n\nResponde ÚNICAMENTE con un objeto JSON válido que cumpla este JSON Schema "
    "(sin texto adicional):\n{schema}"
)


def require_limits(max_tokens: int, timeout_seconds: float) -> None:
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("max_tokens debe ser un entero positivo explícito")
    if not timeout_seconds > 0:
        raise ValueError("timeout_seconds debe ser positivo y explícito")


def extract_json_object(text: str) -> str | None:
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else None


def structured_system_prompt(system: str, schema: type[BaseModel]) -> str:
    """System prompt + instrucción con el JSON Schema del contrato (común a todo proveedor)."""
    contract = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return system + STRUCTURED_INSTRUCTION.format(schema=contract)


def parse_structured(raw: RawCompletion, schema: type[T], provider: str) -> StructuredResult[T]:
    """Valida el texto con Pydantic v2; cualquier fallo -> `ProviderSchemaError` con tokens."""
    candidate = extract_json_object(raw.text)
    if candidate is None:
        raise ProviderSchemaError(provider, raw.input_tokens, raw.output_tokens)
    try:
        value = schema.model_validate_json(candidate)
    except ValidationError:
        raise ProviderSchemaError(provider, raw.input_tokens, raw.output_tokens) from None
    return StructuredResult[T](
        value=value, input_tokens=raw.input_tokens, output_tokens=raw.output_tokens
    )


async def generate_structured_via_text(
    backend: LLMBackend,
    provider: str,
    *,
    model: str,
    system: str,
    user: str,
    schema: type[T],
    max_tokens: int,
    timeout_seconds: float,
) -> StructuredResult[T]:
    require_limits(max_tokens, timeout_seconds)
    raw = await backend.complete(
        model=model,
        system=structured_system_prompt(system, schema),
        user=user,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        effort="low",
    )
    return parse_structured(raw, schema, provider)


def validate_tool_calls(
    calls: Sequence[ToolCall],
    tools: Sequence[ToolSpec],
    *,
    provider: str,
    input_tokens: int,
    output_tokens: int,
) -> list[ToolCall]:
    """Rechaza herramientas no ofrecidas, argumentos obligatorios ausentes y claves extra
    cuando el esquema declara `additionalProperties: false`."""
    offered = {tool.name: tool for tool in tools}
    for call in calls:
        spec = offered.get(call.name)
        if spec is None or not _matches(call.arguments, spec.parameters):
            raise ProviderSchemaError(provider, input_tokens, output_tokens)
    return list(calls)


def _matches(arguments: Mapping[str, object], schema: Mapping[str, object]) -> bool:
    required = schema.get("required", [])
    if isinstance(required, list) and any(key not in arguments for key in required):
        return False
    properties = schema.get("properties", {})
    if schema.get("additionalProperties") is False and isinstance(properties, dict):
        return all(key in properties for key in arguments)
    return True


def parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None  # formato fecha HTTP: se ignora (el backoff propio sigue aplicando)
    return seconds if 0 <= seconds <= 3600 else None
