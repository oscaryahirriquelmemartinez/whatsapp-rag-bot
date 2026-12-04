"""Contratos Pydantic v2 de la capa de proveedores (generación estructurada y tool-calling)."""

from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T", bound=BaseModel)


class ToolSpec(BaseModel):
    """Definición neutral de herramienta (JSON Schema en `parameters`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    description: str = Field(max_length=1024)
    parameters: dict[str, object]


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments: dict[str, object]


class ToolCallResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class StructuredResult(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid")

    value: T
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class CallMetadata(BaseModel):
    """Metadatos por llamada: se loguean/trazan; nunca incluyen payloads ni credenciales."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    fallback_used: bool
    latency_ms: float = Field(ge=0)
    ttft_ms: float | None = None  # None: sin streaming (no se inventa)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0)
