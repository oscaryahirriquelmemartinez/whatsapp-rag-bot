"""Excepciones de dominio normalizadas: el agente nunca ve errores crudos de un SDK.

Reglas:
- Los mensajes solo contienen tipo de error, proveedor y estado HTTP. Nunca cuerpos de
  respuesta, URLs, headers ni claves.
- Las clases nuevas heredan de las históricas para no romper ningún `except` existente.
- Semántica de reintento (la aplica `LLMGateway`): solo `LLMTransportError` (incluye
  `ProviderTimeoutError`) y `LLMHTTPError` con estado 429/500/502/503/504 se reintentan.
  `ProviderClientError` (4xx no transitorios) y `BilledError` (incl. `ProviderSchemaError`)
  nunca se reintentan.
"""

from src.tools.http import RETRYABLE_STATUS

TRANSIENT_STATUS = RETRYABLE_STATUS  # 429, 500, 502, 503, 504


def _label(base: str, provider: str | None) -> str:
    return f"{base} [{provider}]" if provider else base


class LLMHTTPError(RuntimeError):
    def __init__(self, status_code: int, *, provider: str | None = None) -> None:
        super().__init__(_label(f"LLM HTTP {status_code}", provider))
        self.status_code = status_code
        self.provider = provider


class LLMTransportError(RuntimeError):
    """Timeout o fallo de red hacia el proveedor."""


class BilledError(RuntimeError):
    """Error tras una llamada que sí consumió tokens (se cobran aunque no haya texto útil)."""

    def __init__(self, message: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        super().__init__(message)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


_BilledError = BilledError  # alias histórico (antes privado en src/agents/llm.py)


class LLMRefusalError(BilledError):
    """El modelo se negó (stop_reason == "refusal")."""


class LLMEmptyError(BilledError):
    """Respuesta sin texto (p. ej. `max_tokens` agotado por razonamiento)."""


class LLMUnavailableError(RuntimeError):
    """Fallaron el modelo principal y el de fallback. Es lo único que ve el agente."""

    def __init__(self, message: str, wasted_cost_usd: float = 0.0) -> None:
        super().__init__(message)
        self.wasted_cost_usd = wasted_cost_usd


# ----- Errores normalizados por proveedor ------------------------------------------------------


class ProviderTimeoutError(LLMTransportError):
    """El proveedor no respondió a tiempo. Reintentable."""

    def __init__(self, provider: str | None = None) -> None:
        super().__init__(_label("timeout", provider))
        self.provider = provider


class ProviderRateLimitError(LLMHTTPError):
    """HTTP 429. Reintentable."""

    def __init__(
        self, *, provider: str | None = None, retry_after_seconds: float | None = None
    ) -> None:
        super().__init__(429, provider=provider)
        self.retry_after_seconds = retry_after_seconds


class ProviderHTTPError(LLMHTTPError):
    """HTTP 500/502/503/504 (transitorio). Reintentable."""

    def __init__(self, status_code: int, *, provider: str | None = None) -> None:
        if status_code not in TRANSIENT_STATUS or status_code == 429:
            raise ValueError(f"ProviderHTTPError solo admite 5xx transitorios, no {status_code}")
        super().__init__(status_code, provider=provider)


class ProviderClientError(LLMHTTPError):
    """4xx u otro estado no transitorio (400/401/403/404/422...). NO se reintenta."""

    def __init__(self, status_code: int, *, provider: str | None = None) -> None:
        if status_code in TRANSIENT_STATUS:
            raise ValueError(f"ProviderClientError no admite estados transitorios: {status_code}")
        super().__init__(status_code, provider=provider)


class ProviderSchemaError(BilledError):
    """La respuesta no cumple el contrato (tokens ya facturados). NO se reintenta:
    se pasa directamente al modelo/proveedor de respaldo."""

    def __init__(
        self, provider: str | None = None, input_tokens: int = 0, output_tokens: int = 0
    ) -> None:
        super().__init__(_label("schema_error", provider), input_tokens, output_tokens)
        self.provider = provider


def http_error(
    status_code: int, *, provider: str | None = None, retry_after_seconds: float | None = None
) -> LLMHTTPError:
    """Mapea un estado HTTP no exitoso a la excepción de dominio correcta."""
    if status_code == 429:
        return ProviderRateLimitError(provider=provider, retry_after_seconds=retry_after_seconds)
    if status_code in TRANSIENT_STATUS:
        return ProviderHTTPError(status_code, provider=provider)
    return ProviderClientError(status_code, provider=provider)


def is_retryable(exc: BaseException) -> bool:
    """Misma regla que aplica `LLMGateway._with_retries` (documental y para tests)."""
    if isinstance(exc, LLMTransportError):
        return True
    if isinstance(exc, LLMHTTPError):
        return exc.status_code in TRANSIENT_STATUS
    return False
