from typing import Any

import pytest
from pydantic import ValidationError

from src.schemas.chat import (
    LEGAL_DISCLAIMERS,
    DisallowedURLError,
    HandoffData,
    RAGDecision,
    validate_output_urls,
)


def decision(**overrides: Any) -> RAGDecision:
    data: dict[str, Any] = {
        "action": "answer",
        "language": "es",
        "confidence": 0.95,
        "answer": "Claro, te ayudo.",
    }
    data.update(overrides)
    return RAGDecision(**data)


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        HandoffData.model_validate({"nombre": "Ana", "otro": "x"})
    with pytest.raises(ValidationError):
        RAGDecision.model_validate(
            {"action": "answer", "language": "es", "confidence": 0.9, "answer": "x", "extra": 1}
        )


def test_missing_fields() -> None:
    data = HandoffData(nombre="Ana", correo="ana@example.com")
    assert data.missing_fields == ["nombre_de_la_agencia", "manager", "numero_de_pedido"]


def test_valid_answer_is_kept() -> None:
    assert decision().action == "answer"


def test_low_confidence_forces_handoff() -> None:
    d = decision(confidence=0.5)
    assert d.action == "handoff"
    assert d.handoff_reason == "low_confidence"


def test_monetization_without_citation_forces_handoff() -> None:
    d = decision(monetization_inferred=True)
    assert d.action == "handoff"
    assert d.handoff_reason == "unsupported_monetization_inference"


def test_monetization_with_citation_allowed() -> None:
    d = decision(monetization_inferred=True, exact_citation="Pagamos 5% de comisión.")
    assert d.action == "answer"


def test_angry_user_forces_handoff() -> None:
    d = decision(user_angry=True)
    assert d.action == "handoff"
    assert d.handoff_reason == "angry_user"


@pytest.mark.parametrize("language", ["es", "en"])
def test_legal_requires_disclaimer(language: str) -> None:
    with pytest.raises(ValidationError):
        decision(language=language, legal_topic=True)
    ok = decision(
        language=language,
        legal_topic=True,
        answer=f"Respuesta. {LEGAL_DISCLAIMERS[language]}",
    )
    assert ok.action == "answer"


def test_legal_disclaimer_must_match_language() -> None:
    with pytest.raises(ValidationError):
        decision(language="en", legal_topic=True, answer=f"Hi. {LEGAL_DISCLAIMERS['es']}")


ALLOWED = {"example.com"}


def test_allowed_urls_pass() -> None:
    text = "Mira https://example.com/a y https://docs.example.com/b."
    assert validate_output_urls(text, ALLOWED) == text


@pytest.mark.parametrize(
    "text",
    [
        "Visita https://evil.com/x",
        "Visita www.evil.com",
        "https://example.com.evil.com/login",
        "https://notexample.com",
    ],
)
def test_unauthorized_urls_blocked(text: str) -> None:
    with pytest.raises(DisallowedURLError):
        validate_output_urls(text, ALLOWED)


@pytest.mark.parametrize(
    "text",
    [
        "Ver https://example.com.evil.com/login",  # ataque de sufijo
        "Ver [aquí](https://example.com.evil.com)",
        "Ver https://example.com@evil.com/x",  # credenciales embebidas
        "Ver https://user:pass@example.com/x",
        "Ver [aquí](https://example.com@evil.com)",
        "Ver [clic](javascript:alert(1))",  # esquemas no http(s)
        "Ver file:///etc/passwd",
        "Ver ftp://example.com/x",
        "Ver [x](data:text/html;base64,AAAA)",
    ],
)
def test_url_attack_vectors_blocked(text: str) -> None:
    with pytest.raises(DisallowedURLError):
        validate_output_urls(text, ALLOWED)


def test_markdown_links_validated() -> None:
    ok = "Ver [docs](https://docs.example.com/a) y [home](http://example.com)."
    assert validate_output_urls(ok, ALLOWED) == ok
    with pytest.raises(DisallowedURLError) as exc:
        validate_output_urls("[ok](https://example.com) [mal](https://evil.com)", ALLOWED)
    assert exc.value.blocked == ["https://evil.com"]


@pytest.mark.parametrize(
    "text",
    [
        "Ver https://evil.com\\.example.com",  # backslash
        "Ver https:evil.com",  # esquema malformado
        "Ver http:evil.com",
        "Ver https:\\\\evil.com",
        "Ver [x](https:evil.com)",
        "Entra a evil.com/login",  # dominio sin esquema auto-enlazado
        "Entra a bit.ly/abc",
        "Entra a sub.evil.com",
        "Entra a www.evil.com",
        "Entra a example.com.evil.com/x",
        "Entra a evil.com:8080/x",
        "Ver https://evil。com/x",  # punto ideográfico normalizado por IDNA
        "Ver https://example.com..evil.com",
        "Ver https://.evil.com",
        "Ver https://example.com./x",
    ],
)
def test_malformed_and_bare_urls_blocked(text: str) -> None:
    with pytest.raises(DisallowedURLError):
        validate_output_urls(text, ALLOWED)


@pytest.mark.parametrize(
    "text",
    [
        "Escríbenos a soporte@empresa.com",
        "Usa la versión 2.1 o la v2.1.3",
        "Adjunto archivo.pdf, foto.png y data.json",
        "El costo es $10.50 USD",
        "Pesa 3.5 kg y mide 10.50 m",
    ],
)
def test_false_positives_not_blocked(text: str) -> None:
    assert validate_output_urls(text, ALLOWED) == text


def test_bare_allowed_domain_passes() -> None:
    text = "Entra a example.com/login o a docs.example.com."
    assert validate_output_urls(text, ALLOWED) == text


def test_blocked_list_reports_offending_url_only() -> None:
    with pytest.raises(DisallowedURLError) as exc:
        validate_output_urls("Escribe a soporte@empresa.com o visita bit.ly/abc", ALLOWED)
    assert exc.value.blocked == ["bit.ly/abc"]


@pytest.mark.parametrize("text", ["Entra a evil.рф", "Entra a evil.中国", "Entra a ｅｖｉｌ.com/x"])
def test_unicode_bare_domains_blocked(text: str) -> None:
    with pytest.raises(DisallowedURLError):
        validate_output_urls(text, ALLOWED)


def test_more_file_names_not_blocked() -> None:
    text = "Adjunto style.css, setup.exe y backup.tar.gz"
    assert validate_output_urls(text, ALLOWED) == text


@pytest.mark.parametrize(
    "text",
    [
        "Hola.Gracias",
        "Usa p.ej. tu correo",
        "Envíos a EE.UU. disponibles",
        "versión 2.1",
        "guia.pdf",
        "data.json",
        "soporte@empresa.com",
        "Error.Intenta de nuevo",
    ],
)
def test_spanish_false_positives_are_allowed(text: str) -> None:
    assert validate_output_urls(text, ALLOWED) == text


@pytest.mark.parametrize(
    "text",
    [
        "evil.com/login",
        "bit.ly/abc",
        "sub.evil.mx",
        "evil.рф",
        "ｅｖｉｌ.com",
        "evil.xn--p1ai",
        "www.evil.foo",
        "https://evil.com\\.allowed.com",
        "https:evil.com",
        "https:\\\\evil.com",
        "evil.foo/a\\b",
    ],
)
def test_bare_domains_and_malformed_urls_still_blocked(text: str) -> None:
    with pytest.raises(DisallowedURLError):
        validate_output_urls(text, ALLOWED)
