"""Contratos estrictos (extra="forbid") de herramientas, enrutador y acciones pendientes (HITL)."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.tools.crm import ORDER_ID_PATTERN

ToolName = Literal[
    "search_knowledge",
    "check_business_hours",
    "crm_lookup",
    "crm_create_ticket",
    "crm_cancel_order",
]
ToolStatus = Literal["ok", "error", "hitl_pending"]
Route = Literal[
    "rag", "business_hours", "crm_lookup", "human_handoff", "cancel_order", "agentic"
]
Lang = Literal["es", "en"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchKnowledgeArgs(_Strict):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class BusinessHoursArgs(_Strict):
    pass


class CrmLookupArgs(_Strict):
    """Sin argumentos: el teléfono sale siempre del contexto autenticado, nunca del modelo."""


class CrmCreateTicketArgs(_Strict):
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class CrmCancelOrderArgs(_Strict):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    reason: str | None = Field(default=None, max_length=200)


class ToolContext(_Strict):
    """Datos de confianza del turno. Los argumentos del modelo no pueden sobrescribirlos."""

    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    message_id: str = ""
    language: Lang = "es"
    acl_groups: list[str] = Field(default_factory=list)


class ToolResult(_Strict):
    tool: ToolName
    status: ToolStatus
    summary: str = ""
    data: dict[str, str | int | bool | None] = Field(default_factory=dict)
    schema_error: bool = False


class PendingAction(_Strict):
    action_id: str
    tool: ToolName
    args: dict[str, Any]
    language: Lang


class RouteParams(_Strict):
    order_id: str | None = None


class RouteDecision(_Strict):
    route: Route
    confidence: float = Field(ge=0.0, le=1.0)
    language: Lang
    params: RouteParams = Field(default_factory=RouteParams)
    intents: list[str] = Field(default_factory=list)


class PlannerStep(_Strict):
    kind: Literal["tool", "finish"]
    tool: ToolName | None = None
    args: dict[str, Any] = Field(default_factory=dict)
