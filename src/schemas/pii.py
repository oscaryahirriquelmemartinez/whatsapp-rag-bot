"""Contrato de la redacción determinista de PII: nunca contiene los valores originales."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PIICategory = Literal["email", "phone", "card", "id", "secret"]
PII_CATEGORIES: tuple[PIICategory, ...] = ("email", "phone", "card", "id", "secret")

PII_MARKERS: dict[PIICategory, str] = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "card": "[REDACTED_CARD]",
    "id": "[REDACTED_ID]",
    "secret": "[REDACTED_SECRET]",
}


class RedactedEntity(BaseModel):
    """Rastro de una entidad redactada: categoría y posición en el texto ORIGINAL, sin valor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: PIICategory
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class RedactionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    entities: list[RedactedEntity] = Field(default_factory=list)

    @property
    def counts(self) -> dict[PIICategory, int]:
        counts: dict[PIICategory, int] = dict.fromkeys(PII_CATEGORIES, 0)
        for entity in self.entities:
            counts[entity.category] += 1
        return counts

    @property
    def total(self) -> int:
        return len(self.entities)

    @property
    def categories(self) -> list[PIICategory]:
        """Categorías presentes, en orden canónico y sin duplicados."""
        present = {e.category for e in self.entities}
        return [c for c in PII_CATEGORIES if c in present]
