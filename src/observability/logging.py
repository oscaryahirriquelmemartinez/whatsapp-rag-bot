"""Logger JSON estructurado con enmascaramiento de PII y secretos."""

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_SENSITIVE_KEY_PARTS = (
    "authorization",
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "cookie",
    "credential",
    "private_key",
    "signature",
)
# Métricas de uso de LLM: contienen "token" pero no son secretos.
_USAGE_KEY_SUFFIX = "_tokens"
_SECRET_PATTERNS = (
    (re.compile(r"(://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\bBasic\s+[A-Za-z0-9+/=._~-]{8,}", re.IGNORECASE), "Basic [REDACTED]"),
    (re.compile(r"\bsk[-_][A-Za-z0-9_-]{8,}"), "[REDACTED_KEY]"),
    (
        re.compile(
            r"\b((?:[\w-]*(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key))\s*=\s*)"
            r"[^\s&;\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(\bauthorization\s*[:=]\s*)(?!(?:Bearer|Basic) \[REDACTED\])"
            r"[^\s,;]+(?:\s+[A-Za-z0-9\-._~+/=]+)?",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)
_STANDARD_ATTRS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}

GENERIC_CLIENT_ERROR = "Ocurrió un error interno. Intenta de nuevo más tarde."


def is_sensitive_key(key: str, value: Any = None) -> bool:
    normalized = key.lower().replace("-", "_")
    is_count = isinstance(value, int | float) and not isinstance(value, bool)
    if is_count and (normalized.endswith(_USAGE_KEY_SUFFIX) or normalized == "max_tokens"):
        return False
    return any(part in normalized for part in _SENSITIVE_KEY_PARTS)


def redact_secrets(text: str) -> str:
    """Redacta `Bearer ...`, `Basic ...` y claves tipo `sk-...` embebidas en texto."""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def mask_pii(text: str) -> str:
    """Redacta secretos y enmascara correos y teléfonos dentro de un texto."""
    return _PHONE_RE.sub("[PHONE]", _EMAIL_RE.sub("[EMAIL]", redact_secrets(text)))


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]" if is_sensitive_key(str(k), v) else _sanitize(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple | set | frozenset):
        items = list(value)
        # Pares (nombre, valor) como los de `headers.items()` de httpx/requests.
        if len(items) == 2 and isinstance(items[0], str) and is_sensitive_key(items[0], items[1]):
            return [items[0], "[REDACTED]"]
        return [_sanitize(v) for v in items]
    if value is None or isinstance(value, bool | int | float):
        return value
    return mask_pii(str(value))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": mask_pii(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key in _STANDARD_ATTRS or key.startswith("_"):
                continue
            payload[key] = "[REDACTED]" if is_sensitive_key(key, value) else _sanitize(value)
        if record.exc_info and record.exc_info[0] is not None:
            # Solo el tipo de excepción: nunca el stack trace crudo.
            payload["error_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
