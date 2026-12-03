"""Logger JSON estructurado con enmascaramiento de PII y secretos."""

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_SENSITIVE_KEYS = frozenset(
    {"authorization", "api_key", "token", "secret", "password", "cookie", "x-signature"}
)
_STANDARD_ATTRS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}

GENERIC_CLIENT_ERROR = "Ocurrió un error interno. Intenta de nuevo más tarde."


def mask_pii(text: str) -> str:
    """Enmascara correos y teléfonos dentro de un texto."""
    return _PHONE_RE.sub("[PHONE]", _EMAIL_RE.sub("[EMAIL]", text))


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]" if str(k).lower() in _SENSITIVE_KEYS else _sanitize(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple | set | frozenset):
        return [_sanitize(v) for v in value]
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
            payload[key] = "[REDACTED]" if key.lower() in _SENSITIVE_KEYS else _sanitize(value)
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
