"""Contratos de ingesta y búsqueda. `tenant_id` es obligatorio en todos."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

TenantId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
SourceId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
Language = Literal["es", "en"]


def _clean_groups(groups: list[str]) -> list[str]:
    """Grupos ACL: sin vacíos ni espacios, sin duplicados, longitud acotada."""
    cleaned = [g.strip() for g in groups]
    if any(not g or len(g) > 128 or "\x00" in g for g in cleaned):
        raise ValueError("acl_groups no admite valores vacíos, NUL ni > 128 caracteres")
    return list(dict.fromkeys(cleaned))


class DocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: TenantId
    source_id: SourceId
    title: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1)
    language: Language = "es"
    source_uri: str | None = None
    acl_groups: list[str] = Field(default_factory=list)
    is_monetization_sensitive: bool = False
    is_legal_sensitive: bool = False

    @field_validator("acl_groups")
    @classmethod
    def _acl_clean(cls, value: list[str]) -> list[str]:
        return _clean_groups(value)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text no puede estar vacío")
        return value

    @field_validator("tenant_id", "source_id", "title", "text", "source_uri")
    @classmethod
    def _no_nul(cls, value: str | None) -> str | None:
        if value is not None and "\x00" in value:
            raise ValueError("el carácter NUL no está permitido")
        return value


class IngestResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    status: Literal["created", "updated", "unchanged"]
    chunks: int


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: TenantId
    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=20)
    acl_groups: list[str] = Field(default_factory=list)

    @field_validator("acl_groups")
    @classmethod
    def _acl_clean(cls, value: list[str]) -> list[str]:
        return _clean_groups(value)


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source_id: str
    title: str
    chunk_index: int
    content: str
    language: Language
    is_monetization_sensitive: bool
    is_legal_sensitive: bool
    score: float
    vector_rank: int | None = None
    lexical_rank: int | None = None
    rerank_score: float | None = None
