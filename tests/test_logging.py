import json
import logging

from src.observability.logging import JsonFormatter, mask_pii


def test_mask_pii() -> None:
    masked = mask_pii("a ana@example.com y +52 55 1234 5678")
    assert masked == "a [REDACTED_EMAIL] y [REDACTED_PHONE]"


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
    assert data["message"] == "tel [REDACTED_PHONE]"
    assert data["headers"]["Authorization"] == "[REDACTED]"
    assert data["error_type"] == "ValueError"
    assert "Traceback" not in out and "Bearer" not in out


def _format(message: str = "m", **extra: object) -> dict[str, object]:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, message, (), None)
    for key, value in extra.items():
        record.__dict__[key] = value
    data: dict[str, object] = json.loads(JsonFormatter().format(record))
    return data


JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc-DEF_123"


def test_bearer_basic_and_sk_redacted_in_message() -> None:
    out = _format(
        f"auth Bearer {JWT} y Basic dXNlcjpwYXNzd29yZA== y key sk-ant-api03-AbCdEf123456"
    )
    message = str(out["message"])
    assert "eyJ" not in message and "dXNlcjpw" not in message and "AbCdEf" not in message
    assert "Bearer [REDACTED_SECRET]" in message and "Basic [REDACTED]" in message


def test_secret_patterns_redacted_in_extra_string_values() -> None:
    out = _format(
        detail=f"Authorization: Bearer {JWT}", nested={"msg": "clave sk-1234567890abcdef"}
    )
    assert "eyJ" not in json.dumps(out)
    assert "sk-1234567890abcdef" not in json.dumps(out)


def test_sensitive_keys_redacted_for_plain_str_values() -> None:
    out = _format(
        ctx={
            "crm_api_token": "plain-token-value",
            "x-api-key": "plain-key-value",
            "access_token": "plain-access-value",
            "Set-Cookie": "sid=abc",
            "DB_PASSWORD": "pw",
            "private-key": "pk",
            "client_credentials": "cc",
            "user": "ana",
        }
    )
    ctx = out["ctx"]
    assert isinstance(ctx, dict)
    assert {k: v for k, v in ctx.items() if k != "user"} == {
        k: "[REDACTED]"
        for k in ("crm_api_token", "x-api-key", "access_token", "Set-Cookie", "DB_PASSWORD",
                  "private-key", "client_credentials")
    }
    assert ctx["user"] == "ana"


def test_sensitive_top_level_extras_redacted() -> None:
    out = _format(access_token="abc123", **{"x-api-key": "k"})
    assert out["access_token"] == "[REDACTED]"
    assert out["x-api-key"] == "[REDACTED]"


def test_usage_token_counts_are_not_redacted() -> None:
    out = _format(max_tokens=1024, usage={"prompt_tokens": 5, "completion_tokens": 7})
    assert out["max_tokens"] == 1024
    assert out["usage"] == {"prompt_tokens": 5, "completion_tokens": 7}


def test_header_pairs_and_free_text_secrets_redacted() -> None:
    out = _format(
        "url https://u:pw@host/x?api_key=abc&token=zzz password=hunter2 sk_live_abcdefghijkl",
        headers=[("X-Api-Key", "topsecretval"), ("Accept", "json")],
    )
    dumped = json.dumps(out)
    for leak in ("topsecretval", "hunter2", "u:pw", "=abc", "=zzz", "sk_live_abcdefghijkl"):
        assert leak not in dumped
    assert out["headers"] == [["X-Api-Key", "[REDACTED]"], ["Accept", "json"]]


def test_authorization_token_scheme_redacted() -> None:
    assert "abc123xyz" not in str(_format("Authorization: Token abc123xyz")["message"])


def test_tokens_suffix_exemption_only_for_numbers() -> None:
    out = _format(data={"access_tokens": "realsecret123", "total_tokens": 9})
    assert out["data"] == {"access_tokens": "[REDACTED]", "total_tokens": 9}
