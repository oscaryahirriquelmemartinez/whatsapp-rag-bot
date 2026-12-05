"""Adaptador Anthropic (SDK oficial `anthropic`, asíncrono).

- El cliente subyacente SIEMPRE tiene `max_retries=0`: `LLMGateway` es el único dueño de los
  reintentos (incluso si se inyecta un cliente ya construido).
- Los errores del SDK se traducen a excepciones de dominio con `from None`: la excepción original
  (que referencia request/response) no se encadena ni se propaga.
"""

from collections.abc import Sequence
from typing import TypeVar

import anthropic
from anthropic.types import ToolParam
from pydantic import BaseModel, ValidationError

from src.llm.base import Effort, RawCompletion
from src.llm.errors import (
    LLMEmptyError,
    LLMRefusalError,
    LLMTransportError,
    ProviderSchemaError,
    ProviderTimeoutError,
    http_error,
)
from src.llm.structured import (
    generate_structured_via_text,
    parse_retry_after,
    require_limits,
    validate_tool_calls,
)
from src.llm.types import StructuredResult, ToolCall, ToolCallResult, ToolSpec

T = TypeVar("T", bound=BaseModel)

PROVIDER = "anthropic"


class AnthropicProvider:
    """Implementa `LLMProvider` sobre `AsyncAnthropic`."""

    def __init__(self, api_key: str, *, client: anthropic.AsyncAnthropic | None = None) -> None:
        self._owns_client = client is None
        base = client or anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)
        self._client = base.with_options(max_retries=0)

    @property
    def name(self) -> str:
        return PROVIDER

    def __repr__(self) -> str:  # nunca expone la clave
        return "AnthropicProvider()"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()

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
        try:
            message = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort},
                timeout=timeout_seconds,
            )
        except anthropic.APIStatusError as exc:
            raise _status_error(exc) from None
        except anthropic.APITimeoutError:
            raise ProviderTimeoutError(PROVIDER) from None
        except anthropic.APIConnectionError:
            raise LLMTransportError(f"connection [{PROVIDER}]") from None
        tokens_in, tokens_out = message.usage.input_tokens, message.usage.output_tokens
        if message.stop_reason == "refusal":
            raise LLMRefusalError(f"refusal [{PROVIDER}]", tokens_in, tokens_out)
        text = "".join(block.text for block in message.content if block.type == "text")
        if not text.strip():
            raise LLMEmptyError(
                f"sin texto (stop_reason={message.stop_reason}) [{PROVIDER}]", tokens_in, tokens_out
            )
        return RawCompletion(text, tokens_in, tokens_out)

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
            PROVIDER,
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
        params: list[ToolParam] = [
            ToolParam(name=t.name, description=t.description, input_schema=dict(t.parameters))
            for t in tools
        ]
        try:
            message = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                tools=params,
                timeout=timeout_seconds,
            )
        except anthropic.APIStatusError as exc:
            raise _status_error(exc) from None
        except anthropic.APITimeoutError:
            raise ProviderTimeoutError(PROVIDER) from None
        except anthropic.APIConnectionError:
            raise LLMTransportError(f"connection [{PROVIDER}]") from None
        tokens_in, tokens_out = message.usage.input_tokens, message.usage.output_tokens
        if message.stop_reason == "refusal":
            raise LLMRefusalError(f"refusal [{PROVIDER}]", tokens_in, tokens_out)
        texts: list[str] = []
        calls: list[ToolCall] = []
        try:
            for block in message.content:
                if block.type == "text":
                    texts.append(block.text)
                elif block.type == "tool_use":
                    calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))
        except ValidationError:
            raise ProviderSchemaError(PROVIDER, tokens_in, tokens_out) from None
        validate_tool_calls(
            calls, tools, provider=PROVIDER, input_tokens=tokens_in, output_tokens=tokens_out
        )
        text = "".join(texts).strip() or None
        if text is None and not calls:
            raise LLMEmptyError(f"sin texto ni herramientas [{PROVIDER}]", tokens_in, tokens_out)
        return ToolCallResult(
            text=text, tool_calls=calls, input_tokens=tokens_in, output_tokens=tokens_out
        )


def _status_error(exc: anthropic.APIStatusError) -> Exception:
    retry_after = parse_retry_after(exc.response.headers.get("retry-after"))
    return http_error(exc.status_code, provider=PROVIDER, retry_after_seconds=retry_after)
