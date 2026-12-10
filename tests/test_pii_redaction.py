"""Redacción determinista de PII en frontera: detectores, falsos positivos e integración."""

import json
import logging
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.agents.guardrails import redact_user_message
from src.agents.orchestrator import AgentOrchestrator
from src.agents.pii import luhn_valid, redact_for_llm, redact_pii
from src.agents.rag import build_user_prompt, redaction_counts
from src.agents.tool_loop import LLMPlanner
from src.config import Settings
from src.observability.logging import JsonFormatter, is_sensitive_key, mask_pii
from src.observability.tracing import configure_tracing, record_redaction, shutdown_tracing, stage
from src.schemas.agent import AgentResult, LLMUsage
from src.schemas.chat import RAGDecision
from src.schemas.memory import HistoryMessage
from src.schemas.pii import PII_MARKERS, RedactedEntity
from src.schemas.retrieval import RetrievedChunk
from src.schemas.tools import RouteDecision, ToolContext, ToolResult

VALID_CARDS = [
    "4111 1111 1111 1111",  # Visa de prueba
    "4539578763621486",
    "5555-5555-5555-4444",  # Mastercard de prueba
    "378282246310005",  # Amex (15 dígitos)
]
INVALID_CARDS = ["4111 1111 1111 1112", "4539578763621487", "1234567812345678"]

OPENAI_KEY = "sk-proj-AbCdEfGhIjKlMnOp1234567890"
GROQ_KEY = "gsk_AbCdEfGhIjKlMnOpQrStUv1234567890"
GOOGLE_KEY = "AIzaSyA1234567890abcdefghijklmnopqrstu"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc-DEF_123"


def redacted(text: str) -> str:
    return redact_pii(text).text


# ===== Correos ===============================================================================
@pytest.mark.parametrize(
    "email", ["ana@example.com", "ana.perez+tag@sub.example.com.mx", "J_DOE-99@empresa.io"]
)
def test_emails_are_redacted(email: str) -> None:
    result = redact_pii(f"mi correo es {email}, gracias")
    assert result.text == "mi correo es [REDACTED_EMAIL], gracias"
    assert result.counts["email"] == 1


# ===== Teléfonos =============================================================================
@pytest.mark.parametrize(
    "phone",
    [
        "+52 55 1234 5678",
        "+5215512345678",
        "55 1234 5678",
        "(55) 1234-5678",
        "+1 (415) 555-2671",
        "612 345 678",
        "+34 612-345-678",
        "5512345678",
    ],
)
def test_phones_are_redacted(phone: str) -> None:
    result = redact_pii(f"llámame al {phone} porfa")
    assert result.text == "llámame al [REDACTED_PHONE] porfa"
    assert result.counts == {"email": 0, "phone": 1, "card": 0, "id": 0, "secret": 0}


# ===== Tarjetas con Luhn =====================================================================
@pytest.mark.parametrize("card", VALID_CARDS)
def test_luhn_valid_cards_are_redacted(card: str) -> None:
    assert luhn_valid("".join(ch for ch in card if ch.isdigit()))
    result = redact_pii(f"mi tarjeta {card} vence pronto")
    assert result.text == "mi tarjeta [REDACTED_CARD] vence pronto"
    assert result.counts["card"] == 1


@pytest.mark.parametrize("card", INVALID_CARDS)
def test_luhn_invalid_numbers_are_never_cards(card: str) -> None:
    assert not luhn_valid("".join(ch for ch in card if ch.isdigit()))
    result = redact_pii(f"número {card}")
    assert result.counts["card"] == 0
    assert "[REDACTED_CARD]" not in result.text


def test_luhn_rejects_non_digits() -> None:
    assert not luhn_valid("4111-1111") and not luhn_valid("")


# ===== Documentos de identidad ===============================================================
@pytest.mark.parametrize(
    "text",
    [
        "CURP GODE561231HDFRRN09",
        "RFC GODE561231GR8",
        "DNI 12345678Z",
        "mi dni es 12345678-Z",
        "SSN 123-45-6789",
        "pasaporte: G12345678",
        "cédula n° 1.234.567-8",
        "passport #X1234567",
    ],
)
def test_identity_documents_are_redacted(text: str) -> None:
    result = redact_pii(text)
    assert result.counts["id"] == 1, result.text
    assert "[REDACTED_ID]" in result.text
    assert not any(ch.isdigit() for ch in result.text), result.text


def test_unlabeled_dni_requires_valid_control_letter() -> None:
    assert redacted("12345678Z") == "[REDACTED_ID]"
    assert "[REDACTED_ID]" not in redacted("12345678A")  # letra de control incorrecta


def test_invalid_ssn_ranges_are_not_ids() -> None:
    for fake in ("000-12-3456", "666-12-3456", "123-00-4567"):
        assert redact_pii(fake).counts["id"] == 0


# ===== Credenciales ==========================================================================
@pytest.mark.parametrize("secret", [OPENAI_KEY, GROQ_KEY, GOOGLE_KEY, "sk_live_abcdefghijklmn"])
def test_api_keys_are_redacted(secret: str) -> None:
    result = redact_pii(f"usa la clave {secret} ok")
    assert result.text == "usa la clave [REDACTED_SECRET] ok"
    assert result.counts["secret"] == 1


def test_bearer_token_keeps_scheme_and_hides_value() -> None:
    assert redacted(f"Authorization: Bearer {JWT}") == "Authorization: Bearer [REDACTED_SECRET]"


# ===== Falsos positivos (REGLA CRÍTICA) ======================================================
@pytest.mark.parametrize(
    "text",
    [
        "mi pedido ORD-12345 no llega",
        "cancela PED-9981 por favor",
        "ORD-1234567890 y PED-12",
        "el código es ALFA-SECRET-55",
        "y el otro BETA-SECRET-77",
        "llega el 2024-01-15",
        "llega el 15/01/2024",
        "llega el 15-01-2024",
        "llega el 15.01.2024",
        "cuesta $1,250.00",
        "son 12.500.000 pesos",
        "total 1500.00 MXN",
        "pagué 25 000 000 pesos",
        "atendemos 9:00-18:00",
        "en 5 a 10 días hábiles, año 2025",
        "versión 1.2.3 build 20240115",
        "referencia ES12 y EN34",
    ],
)
def test_operational_data_is_never_redacted(text: str) -> None:
    result = redact_pii(text)
    assert result.text == text
    assert result.total == 0


def test_order_ids_survive_next_to_real_pii() -> None:
    text = "pedido ORD-12345, correo ana@example.com, tel +52 55 1234 5678, código ALFA-SECRET-55"
    result = redact_pii(text)
    assert result.text == (
        "pedido ORD-12345, correo [REDACTED_EMAIL], tel [REDACTED_PHONE], código ALFA-SECRET-55"
    )
    assert result.categories == ["email", "phone"]


# ===== Determinismo, idempotencia y trazabilidad =============================================
MIXED = (
    f"Soy ana@example.com, tarjeta 4111 1111 1111 1111, CURP GODE561231HDFRRN09, "
    f"tel 55 1234 5678 y key {OPENAI_KEY}"
)


def test_redaction_is_deterministic_and_idempotent() -> None:
    first = redact_pii(MIXED)
    assert redact_pii(MIXED) == first
    assert redact_pii(first.text).text == first.text
    assert redact_pii(first.text).total == 0


def test_entities_are_traceable_without_original_values() -> None:
    result = redact_pii(MIXED)
    assert result.counts == {"email": 1, "phone": 1, "card": 1, "id": 1, "secret": 1}
    assert result.categories == ["email", "phone", "card", "id", "secret"]
    for entity in result.entities:
        assert set(entity.model_dump()) == {"category", "start", "end"}
        assert MIXED[entity.start : entity.end]  # posición rastreable en el texto original
    dumped = result.model_dump_json()
    for leak in ("ana@example.com", "4111", "GODE561231", "1234 5678", OPENAI_KEY):
        assert leak not in dumped


def test_entity_contract_forbids_extra_fields() -> None:
    with pytest.raises(ValueError):
        RedactedEntity.model_validate({"category": "email", "start": 0, "end": 3, "value": "x"})


def test_markers_contract() -> None:
    assert set(PII_MARKERS.values()) == {
        "[REDACTED_EMAIL]",
        "[REDACTED_PHONE]",
        "[REDACTED_CARD]",
        "[REDACTED_ID]",
        "[REDACTED_SECRET]",
    }


def test_categories_filter_and_llm_flag() -> None:
    text = f"ana@example.com {OPENAI_KEY}"
    assert redact_for_llm(text, enabled=True).text == "[REDACTED_EMAIL] [REDACTED_SECRET]"
    # Con PII_REDACTION_ENABLED=false las credenciales se redactan igualmente.
    assert redact_for_llm(text, enabled=False).text == "ana@example.com [REDACTED_SECRET]"
    assert redact_user_message(text).text == "[REDACTED_EMAIL] [REDACTED_SECRET]"


def test_empty_text() -> None:
    assert redact_pii("").text == "" and redact_pii("").total == 0


def test_settings_flag_defaults_to_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PII_REDACTION_ENABLED", raising=False)
    assert Settings(_env_file=None).pii_redaction_enabled is True  # type: ignore[call-arg]
    monkeypatch.setenv("PII_REDACTION_ENABLED", "false")
    assert Settings(_env_file=None).pii_redaction_enabled is False  # type: ignore[call-arg]


# ===== Frontera hacia el LLM (prompt del RAG) ================================================
def _chunk(content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        source_id="s1",
        title="t",
        chunk_index=0,
        content=content,
        language="es",
        is_monetization_sensitive=False,
        is_legal_sensitive=False,
        score=1.0,
    )


def test_rag_prompt_redacts_question_and_history() -> None:
    history = [HistoryMessage(role="user", content="mi tarjeta es 4111 1111 1111 1111")]
    question = f"pedido ORD-12345, mi correo ana@example.com y key {GROQ_KEY}"
    prompt = build_user_prompt(question, history, [_chunk("doc")], "es")
    for leak in ("4111", "ana@example.com", GROQ_KEY):
        assert leak not in prompt
    assert "ORD-12345" in prompt and "[REDACTED_CARD]" in prompt
    counts = redaction_counts(question, history)
    assert counts == {"email": 1, "phone": 0, "card": 1, "id": 0, "secret": 1}


def test_rag_prompt_with_flag_disabled_only_redacts_secrets() -> None:
    prompt = build_user_prompt(
        f"ana@example.com {OPENAI_KEY}", [], [_chunk("doc")], "es", pii_redaction_enabled=False
    )
    assert "ana@example.com" in prompt and OPENAI_KEY not in prompt


# ===== Frontera de logs y trazas =============================================================
def test_logs_never_write_pii_or_secrets() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "msg %s", (MIXED,), None)
    record.__dict__["detail"] = {"note": MIXED, "order": "ORD-12345"}
    out = JsonFormatter().format(record)
    for leak in ("ana@example.com", "4111 1111", "GODE561231", "1234 5678", OPENAI_KEY):
        assert leak not in out
    data = json.loads(out)
    assert data["detail"]["order"] == "ORD-12345"
    assert "[REDACTED_CARD]" in data["message"]


def test_mask_pii_combines_new_markers_with_legacy_secret_patterns() -> None:
    masked = mask_pii("https://u:pw@host/x password=hunter2 tel 55 1234 5678")
    assert "hunter2" not in masked and "u:pw" not in masked
    assert "[REDACTED_PHONE]" in masked


def test_pii_count_keys_are_not_sensitive_but_only_for_numbers() -> None:
    assert not is_sensitive_key("pii_count_secret", 2)
    assert is_sensitive_key("pii_count_secret", "valor")


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    configure_tracing(exporter=exporter)
    try:
        yield exporter
    finally:
        shutdown_tracing()


def test_span_records_counts_and_categories_without_values(
    spans: InMemorySpanExporter,
) -> None:
    result = redact_pii(MIXED)
    with stage("guardrails", note=MIXED) as span:
        record_redaction(span, result.counts)
    [exported] = spans.get_finished_spans()
    attributes = dict(exported.attributes or {})
    assert attributes["pii_redacted_total"] == 5
    assert attributes["pii_categories"] == "email,phone,card,id,secret"
    assert attributes["pii_count_secret"] == 1 and attributes["pii_count_card"] == 1
    dumped = json.dumps({k: str(v) for k, v in attributes.items()})
    for leak in ("ana@example.com", "4111", "GODE561231", OPENAI_KEY):
        assert leak not in dumped


# ===== Integración en el orquestador =========================================================
class _NoPending:
    async def consume(self, tenant_id: str, user_id: str) -> None:
        return None


class _FixedRouter:
    def __init__(self, route: str) -> None:
        self._route = route

    def route(self, text: str) -> RouteDecision:
        return RouteDecision(route=self._route, confidence=0.9, language="es")  # type: ignore[arg-type]


class _CapturingRag:
    def __init__(self) -> None:
        self.questions: list[str] = []

    async def answer(self, tenant_id: str, question: str, history: Any, **_: Any) -> AgentResult:
        self.questions.append(question)
        return AgentResult(
            decision=RAGDecision(action="answer", language="es", confidence=1.0, answer="ok")
        )


class _CapturingGateway:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(
        self, system: str, user: str, *, budget_seconds: float | None = None
    ) -> tuple[str, LLMUsage]:
        self.prompts.append(user)
        return self.replies.pop(0), LLMUsage(
            model="m", input_tokens=1, output_tokens=1, cost_usd=0.0
        )


class _CapturingExecutor:
    def __init__(self) -> None:
        self.contexts: list[ToolContext] = []

    async def execute(self, tool: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.contexts.append(ctx)
        return ToolResult(tool=tool, status="ok", data={"human_available": True})  # type: ignore[arg-type]


QUESTION = f"pedido ORD-12345, escríbeme a ana@example.com o al +52 55 1234 5678 ({OPENAI_KEY})"


def _orchestrator(route: str, **kwargs: Any) -> AgentOrchestrator:
    return AgentOrchestrator(
        kwargs.pop("rag", None),
        _FixedRouter(route),  # type: ignore[arg-type]
        kwargs.pop("executor", _CapturingExecutor()),
        _NoPending(),  # type: ignore[arg-type]
        **kwargs,
    )


async def test_orchestrator_sends_only_redacted_text_to_rag(
    spans: InMemorySpanExporter,
) -> None:
    rag = _CapturingRag()
    orch = _orchestrator("rag", rag=rag)
    await orch.answer("t", QUESTION, [], user_id="5215512345678")
    [sent] = rag.questions
    assert "ana@example.com" not in sent and OPENAI_KEY not in sent and "1234 5678" not in sent
    assert "ORD-12345" in sent
    guard = next(s for s in spans.get_finished_spans() if s.name == "rag.guardrails")
    attributes = dict(guard.attributes or {})
    assert attributes["pii_redacted_total"] == 3
    assert attributes["pii_categories"] == "email,phone,secret"


async def test_orchestrator_flag_disabled_keeps_pii_but_not_secrets() -> None:
    rag = _CapturingRag()
    orch = _orchestrator("rag", rag=rag, pii_redaction_enabled=False)
    await orch.answer("t", QUESTION, [], user_id="u")
    [sent] = rag.questions
    assert "ana@example.com" in sent and OPENAI_KEY not in sent


async def test_llm_planner_sees_redacted_text_and_user_id_is_untouched() -> None:
    step = json.dumps({"kind": "tool", "tool": "check_business_hours", "args": {}})
    gateway = _CapturingGateway(step, json.dumps({"kind": "finish"}))
    executor = _CapturingExecutor()
    orch = _orchestrator(
        "agentic",
        executor=executor,
        llm_planner=LLMPlanner(gateway),  # type: ignore[arg-type]
    )
    user_id = "5215512345678"  # el wa_id del usuario: lo usan las herramientas internamente
    await orch.answer("t", QUESTION, [], user_id=user_id)
    assert gateway.prompts
    for prompt in gateway.prompts:
        assert "ana@example.com" not in prompt and OPENAI_KEY not in prompt
        assert "ORD-12345" in prompt
    assert executor.contexts and all(ctx.user_id == user_id for ctx in executor.contexts)


# ===== Auditoría de frontera: resultados de herramientas CRM e historial =====================
CRM_EMAIL = "lucia.perez@cliente.mx"
CRM_PHONE = "+52 55 8765 4321"
CRM_ADDRESS = "Av. Reforma 222, Col. Juárez"


class _CrmLeakingExecutor:
    """Simula `crm_lookup`/`get_lead_profile` devolviendo correo, teléfono y dirección."""

    def __init__(self) -> None:
        self.contexts: list[ToolContext] = []
        self.results: list[ToolResult] = []

    async def execute(self, tool: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.contexts.append(ctx)
        result = ToolResult(
            tool=tool,  # type: ignore[arg-type]
            status="ok",
            data={
                "found": True,
                "nombre": "Lucía",
                "correo": CRM_EMAIL,
                "phone": CRM_PHONE,
                "direccion": CRM_ADDRESS,
                "numero_de_pedido": "ORD-12345",
            },
        )
        self.results.append(result)
        return result


async def test_llm_planner_never_receives_crm_tool_output() -> None:
    step = json.dumps({"kind": "tool", "tool": "crm_lookup", "args": {}})
    gateway = _CapturingGateway(step, json.dumps({"kind": "finish"}))
    executor = _CrmLeakingExecutor()
    orch = _orchestrator(
        "agentic",
        executor=executor,
        llm_planner=LLMPlanner(gateway),  # type: ignore[arg-type]
    )
    user_id = "5215512345678"
    await orch.answer("t", "¿qué datos tienen de mí?", [], user_id=user_id)
    assert len(gateway.prompts) == 2  # el 2.º paso ya incluye <tool_results>
    after_tool = gateway.prompts[1]
    assert '"tool": "crm_lookup"' in after_tool and '"status": "ok"' in after_tool
    for prompt in gateway.prompts:
        for leak in (CRM_EMAIL, CRM_PHONE, "8765", CRM_ADDRESS, "Lucía", user_id):
            assert leak not in prompt
    # Lo interno queda intacto: ctx.user_id real y datos de la herramienta sin redactar.
    assert [ctx.user_id for ctx in executor.contexts] == [user_id]
    assert executor.results[0].data["correo"] == CRM_EMAIL


def test_rag_prompt_redacts_crm_data_echoed_in_history() -> None:
    reply = f"Tu perfil: {CRM_EMAIL}, tel. {CRM_PHONE}, pedido ORD-12345"
    history = [
        HistoryMessage(role="user", content="mándame mis datos"),
        HistoryMessage(role="assistant", content=reply),
    ]
    prompt = build_user_prompt("¿y mi pedido?", history, [_chunk("doc")], "es")
    assert CRM_EMAIL not in prompt and "8765" not in prompt
    assert "[REDACTED_EMAIL]" in prompt and "[REDACTED_PHONE]" in prompt
    assert "ORD-12345" in prompt
    assert history[1].content == reply  # el historial almacenado no se muta
