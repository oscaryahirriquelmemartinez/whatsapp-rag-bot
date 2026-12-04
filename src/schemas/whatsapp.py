"""Contratos del webhook de WhatsApp Cloud API.

El payload entrante es de un tercero (Meta) y agrega campos con frecuencia, por eso los modelos
de entrada ignoran campos extra; todo lo que sale de la frontera (`InboundMessage`) es estricto.
"""

from pydantic import BaseModel, ConfigDict, Field


class _MetaModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class WaText(_MetaModel):
    body: str


class WaMessage(_MetaModel):
    id: str
    from_: str = Field(alias="from")
    type: str
    text: WaText | None = None


class WaMetadata(_MetaModel):
    phone_number_id: str


class WaValue(_MetaModel):
    metadata: WaMetadata
    messages: list[WaMessage] = Field(default_factory=list)


class WaChange(_MetaModel):
    field: str
    value: WaValue


class WaEntry(_MetaModel):
    id: str
    changes: list[WaChange] = Field(default_factory=list)


class WaWebhookPayload(_MetaModel):
    object: str
    entry: list[WaEntry] = Field(default_factory=list)


class InboundMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    phone_number_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    message_id: str = Field(min_length=1)
    text: str
