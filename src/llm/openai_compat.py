"""Adaptador OpenAI-compatible (`POST {base_url}/chat/completions`) sobre `httpx.AsyncClient`.

Sirve para OpenAI, Azure OpenAI (vía gateway compatible), OpenRouter, vLLM, Ollama, etc.

- Sin reintentos internos: transporte con `retries=0`; los gobierna `LLMGateway`.
- `timeout_seconds` explícito por petición; `max_tokens` obligatorio.
- Respuesta validada con Pydantic v2; todo fallo de parseo/esquema -> `ProviderSchemaError`.
- Nunca se incluyen headers, clave ni cuerpo crudo en excepciones o logs (`from None`).
- `effort` es una pista exclusiva de Anthropic: aquí se ignora (documentado).
- `generate_structured` envía `response_format={"type": "json_object"}` (modo JSON) además de la
  instrucción con el JSON Schema; la validación estricta sigue siendo Pydantic v2. Los servidores
  que ignoran campos desconocidos siguen funcionando igual.
- TLS: con `use_system_truststore=True` (LLM_USE_SYSTEM_TRUSTSTORE) se valida contra el almacén
  de certificados del sistema vía `truststore`; si no está instalado se usa `verify=True`
  (bundle de certifi). Nunca se desactiva la verificación TLS.
- Los fallos de transporte incluyen el NOMBRE de la excepción de httpx (p. ej. `ConnectError`)
  en el mensaje y en el log estructurado: nunca su texto, URL ni cabeceras.
"""

import json
import ssl
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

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
    parse_retry_after,
    parse_structured,
    require_limits,
    structured_system_prompt,
    validate_tool_calls,
)
from src.llm.types import StructuredResult, ToolCall, ToolCallResult, ToolSpec
from src.observability.logging import get_logger

T = TypeVar("T", bound=BaseModel)

PROVIDER = "openai_compatible"
JSON_OBJECT_FORMAT: dict[str, str] = {"type": "json_object"}

logger = get_logger("whatsapp_rag_bot.llm")


def build_ssl_verify(use_system_truststore: bool) -> ssl.SSLContext | bool:
    """Contexto TLS del transporte: almacén del sistema (`truststore`) o `True` (certifi).

    Nunca devuelve `False`: la verificación de certificados siempre queda activa.
    """
    if not use_system_truststore:
        return True
    try:
        import truststore
    except ImportError:
        logger.info("llm_truststore_unavailable", extra={"tls_verify": "certifi"})
        return True
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


# --- Contrato de la respuesta (entrada EXTERNA: se ignoran campos desconocidos) ---------------
class _Usage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def tokens(self, has_text: bool) -> tuple[int, int]:
        """(entrada, salida). Algunos servidores (p. ej. Gemini en modo OpenAI) reportan
        `completion_tokens=0` aunque devuelven texto: se usa `total - prompt` como respaldo."""
        output = self.completion_tokens
        if output == 0 and has_text and self.total_tokens > self.prompt_tokens:
            output = self.total_tokens - self.prompt_tokens
        return self.prompt_tokens, output


class _Function(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    arguments: str


class _ToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    type: Literal["function"] = "function"
    function: _Function


class _Message(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content: str | None = None
    refusal: str | None = None
    tool_calls: list[_ToolCall] | None = None


class _Choice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: _Message
    finish_reason: str | None = None


class _ChatResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    choices: list[_Choice] = Field(min_length=1)
    usage: _Usage = Field(default_factory=_Usage)


class OpenAICompatibleProvider:
    """Implementa `LLMProvider` sobre la API Chat Completions compatible con OpenAI."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens",
        provider_name: str = PROVIDER,
        use_system_truststore: bool = True,
    ) -> None:
        """`provider_name`: etiqueta para logs/trazas/cooldown (openai, google, groq, ollama...)."""
        if not base_url.strip():
            raise ValueError("base_url es obligatoria para el proveedor openai_compatible")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._name = provider_name or PROVIDER
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            transport=httpx.AsyncHTTPTransport(
                retries=0, verify=build_ssl_verify(use_system_truststore)
            ),
            follow_redirects=False,
        )
        if client is not None and api_key:
            self._headers = headers
        else:
            self._headers = {}
        self._max_tokens_field = max_tokens_field

    @property
    def name(self) -> str:
        return self._name

    def __repr__(self) -> str:  # nunca expone la clave ni headers
        return "OpenAICompatibleProvider()"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "OpenAICompatibleProvider":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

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
        parsed = await self._chat(model, system, user, max_tokens, timeout_seconds, tools=None)
        return self._to_completion(parsed)

    @staticmethod
    def _to_completion(parsed: _ChatResponse) -> RawCompletion:
        choice = parsed.choices[0]
        tokens_in, tokens_out = parsed.usage.tokens(bool((choice.message.content or "").strip()))
        if choice.message.refusal or choice.finish_reason == "content_filter":
            raise LLMRefusalError(f"refusal [{PROVIDER}]", tokens_in, tokens_out)
        text = choice.message.content or ""
        if not text.strip():
            raise LLMEmptyError(
                f"sin texto (finish_reason={choice.finish_reason}) [{PROVIDER}]",
                tokens_in,
                tokens_out,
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
        require_limits(max_tokens, timeout_seconds)
        parsed = await self._chat(
            model,
            structured_system_prompt(system, schema),
            user,
            max_tokens,
            timeout_seconds,
            tools=None,
            response_format=JSON_OBJECT_FORMAT,
        )
        return parse_structured(self._to_completion(parsed), schema, PROVIDER)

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
        payload_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]
        parsed = await self._chat(
            model, system, user, max_tokens, timeout_seconds, tools=payload_tools
        )
        message = parsed.choices[0].message
        has_output = bool((message.content or "").strip()) or bool(message.tool_calls)
        tokens_in, tokens_out = parsed.usage.tokens(has_output)
        if message.refusal:
            raise LLMRefusalError(f"refusal [{PROVIDER}]", tokens_in, tokens_out)
        calls: list[ToolCall] = []
        try:
            for raw in message.tool_calls or []:
                arguments = json.loads(raw.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("arguments no es un objeto")
                calls.append(ToolCall(id=raw.id, name=raw.function.name, arguments=arguments))
        except (ValueError, ValidationError):  # JSONDecodeError es ValueError
            raise ProviderSchemaError(PROVIDER, tokens_in, tokens_out) from None
        validate_tool_calls(
            calls, tools, provider=PROVIDER, input_tokens=tokens_in, output_tokens=tokens_out
        )
        text = (message.content or "").strip() or None
        if text is None and not calls:
            raise LLMEmptyError(f"sin texto ni herramientas [{PROVIDER}]", tokens_in, tokens_out)
        return ToolCallResult(
            text=text, tool_calls=calls, input_tokens=tokens_in, output_tokens=tokens_out
        )

    async def _chat(
        self,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        timeout_seconds: float,
        *,
        tools: list[dict[str, Any]] | None,
        response_format: dict[str, str] | None = None,
    ) -> _ChatResponse:
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            self._max_tokens_field: max_tokens,
        }
        if tools:
            body["tools"] = tools
        if response_format is not None:
            body["response_format"] = response_format
        try:
            response = await self._client.post(
                "/chat/completions",
                json=body,
                headers=self._headers or None,
                timeout=httpx.Timeout(timeout_seconds),
            )
        except httpx.TimeoutException:
            raise ProviderTimeoutError(PROVIDER) from None
        except httpx.TransportError as exc:
            # Solo el nombre de la clase: el texto de httpx puede incluir URL/host del proveedor.
            cause = type(exc).__name__
            logger.warning(
                "llm_transport_error", extra={"provider": self._name, "error_type": cause}
            )
            raise LLMTransportError(f"transport [{PROVIDER}] cause={cause}") from None
        if response.status_code != 200:
            retry_after = parse_retry_after(response.headers.get("retry-after"))
            raise http_error(
                response.status_code, provider=PROVIDER, retry_after_seconds=retry_after
            )
        try:
            return _ChatResponse.model_validate_json(response.content)
        except ValidationError:  # incluye JSON inválido
            raise ProviderSchemaError(PROVIDER) from None
