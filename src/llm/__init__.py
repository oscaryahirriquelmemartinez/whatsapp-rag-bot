"""Capa agnóstica de proveedores LLM: errores de dominio, contratos y Protocols."""

from src.llm.base import Effort, LLMBackend, LLMCompleter, LLMProvider, RawCompletion
from src.llm.errors import (
    BilledError,
    LLMEmptyError,
    LLMHTTPError,
    LLMRefusalError,
    LLMTransportError,
    LLMUnavailableError,
    ProviderClientError,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderSchemaError,
    ProviderTimeoutError,
    http_error,
    is_retryable,
)
from src.llm.types import CallMetadata, StructuredResult, ToolCall, ToolCallResult, ToolSpec

__all__ = [
    "BilledError",
    "CallMetadata",
    "Effort",
    "LLMBackend",
    "LLMCompleter",
    "LLMEmptyError",
    "LLMHTTPError",
    "LLMProvider",
    "LLMRefusalError",
    "LLMTransportError",
    "LLMUnavailableError",
    "ProviderClientError",
    "ProviderHTTPError",
    "ProviderRateLimitError",
    "ProviderSchemaError",
    "ProviderTimeoutError",
    "RawCompletion",
    "StructuredResult",
    "ToolCall",
    "ToolCallResult",
    "ToolSpec",
    "http_error",
    "is_retryable",
]
