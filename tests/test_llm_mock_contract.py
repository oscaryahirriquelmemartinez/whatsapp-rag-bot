"""Paso 3 · Contrato del Protocol `LLMProvider` con el MockProvider (sin red)."""

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from src.llm.base import LLMProvider
from src.llm.errors import LLMEmptyError, ProviderRateLimitError, ProviderSchemaError
from src.llm.mock import MockProvider
from src.llm.types import ToolCall, ToolCallResult, ToolSpec

TOOLS = [
    ToolSpec(
        name="crm_cancel_order",
        description="Cancela un pedido (requiere HITL)",
        parameters={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(name="check_business_hours", description="Horario", parameters={"type": "object"}),
]
LIMITS = {"max_tokens": 128, "timeout_seconds": 2.0}


def result(*calls: ToolCall, text: str | None = None) -> ToolCallResult:
    return ToolCallResult(text=text, tool_calls=list(calls), input_tokens=10, output_tokens=4)


def test_mock_satisfies_the_full_protocol() -> None:
    provider: LLMProvider = MockProvider()  # mypy verifica la conformidad estructural
    assert provider.name == "mock"


async def test_generate_with_tools_returns_typed_calls_and_records_the_request() -> None:
    mock = MockProvider(
        tool_results=[
            result(ToolCall(id="1", name="crm_cancel_order", arguments={"order_id": "A-1"}))
        ]
    )
    out = await mock.generate_with_tools(model="m", system="s", user="u", tools=TOOLS, **LIMITS)
    assert isinstance(out.tool_calls[0], ToolCall) and out.tool_calls[0].arguments == {
        "order_id": "A-1"
    }
    [recorded] = mock.calls
    assert recorded.tools == ("crm_cancel_order", "check_business_hours")
    assert (recorded.max_tokens, recorded.timeout_seconds) == (128, 2.0)


@pytest.mark.parametrize(
    "call",
    [
        ToolCall(id="1", name="drop_database", arguments={}),
        ToolCall(id="1", name="crm_cancel_order", arguments={}),
        ToolCall(id="1", name="crm_cancel_order", arguments={"order_id": "A", "phone": "+52"}),
    ],
    ids=["no-ofrecida", "falta-requerido", "clave-extra"],
)
async def test_tool_calls_violating_the_contract_raise_schema_error(call: ToolCall) -> None:
    mock = MockProvider(tool_results=[result(call)])
    with pytest.raises(ProviderSchemaError) as exc:
        await mock.generate_with_tools(model="m", system="s", user="u", tools=TOOLS, **LIMITS)
    assert exc.value.input_tokens == 10


def test_tool_contract_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ToolCall.model_validate({"id": "1", "name": "x", "arguments": {}, "extra": True})
    with pytest.raises(ValidationError):
        ToolSpec(name="con espacios", description="d", parameters={})
    with pytest.raises(ValidationError):
        ToolCallResult.model_validate({"input_tokens": -1, "output_tokens": 0})


async def test_text_only_empty_and_scripted_errors() -> None:
    mock = MockProvider(default_text="sin herramientas")
    out = await mock.generate_with_tools(model="m", system="s", user="u", tools=TOOLS, **LIMITS)
    assert out.text == "sin herramientas" and out.tool_calls == []
    with pytest.raises(LLMEmptyError):
        await MockProvider(tool_results=[result()]).generate_with_tools(
            model="m", system="s", user="u", tools=TOOLS, **LIMITS
        )
    with pytest.raises(ProviderRateLimitError):
        await MockProvider(tool_results=[ProviderRateLimitError()]).generate_with_tools(
            model="m", system="s", user="u", tools=TOOLS, **LIMITS
        )


@pytest.mark.parametrize(("max_tokens", "seconds"), [(0, 1.0), (10, 0.0)])
async def test_limits_are_mandatory_on_every_method(max_tokens: int, seconds: float) -> None:
    mock = MockProvider()
    with pytest.raises(ValueError):
        await mock.generate_with_tools(
            model="m", system="s", user="u", tools=TOOLS, max_tokens=max_tokens,
            timeout_seconds=seconds,
        )  # fmt: skip
    with pytest.raises(ValueError):
        await mock.complete(
            model="m", system="s", user="u", max_tokens=max_tokens, timeout_seconds=seconds,
            effort="low",
        )  # fmt: skip
    assert mock.calls == []


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str
    confidence: float


async def test_structured_generation_validates_with_pydantic() -> None:
    mock = MockProvider(completions=['Aquí va: {"action": "answer", "confidence": 0.9}'])
    out = await mock.generate_structured(model="m", system="s", user="u", schema=Decision, **LIMITS)
    assert out.value == Decision(action="answer", confidence=0.9)
    for bad in ("sin json", '{"action": "answer"}', '{"action": "a", "confidence": 1, "x": 0}'):
        with pytest.raises(ProviderSchemaError):
            await MockProvider(completions=[bad]).generate_structured(
                model="m", system="s", user="u", schema=Decision, **LIMITS
            )
