import json
import logging

from src.observability.logging import JsonFormatter, mask_pii


def test_mask_pii() -> None:
    assert mask_pii("a ana@example.com y +52 55 1234 5678") == "a [EMAIL] y [PHONE]"


def test_formatter_masks_and_hides_secrets_and_traces() -> None:
    try:
        raise ValueError("boom ana@example.com")
    except ValueError:
        import sys

        record = logging.LogRecord(
            "t", logging.ERROR, __file__, 1, "tel %s", ("+5215512345678",), sys.exc_info()
        )
    record.headers = {"Authorization": "Bearer abc", "ok": "x"}
    out = JsonFormatter().format(record)
    data = json.loads(out)
    assert data["message"] == "tel [PHONE]"
    assert data["headers"]["Authorization"] == "[REDACTED]"
    assert data["error_type"] == "ValueError"
    assert "Traceback" not in out and "Bearer" not in out
