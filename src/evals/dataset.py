"""Dataset sintético y determinista (sin red) para medir Recall@K del retriever híbrido.

Cada documento combina un ÁREA y un ASPECTO; los distractores comparten área o aspecto, de modo
que acertar exige usar ambos términos. Es un test del plumbing de recuperación (SQL, ACL, RRF),
no una medida de calidad semántica con embeddings reales.
"""

from pydantic import BaseModel, ConfigDict

from src.schemas.retrieval import DocumentInput

AREAS_ES = [
    "facturación", "envíos", "devoluciones", "garantía", "registro",
    "comisiones", "pagos", "inventario", "reportes", "notificaciones",
]  # fmt: skip
ASPECTS_ES = [
    ("plazo", "plazos"), ("requisito", "requisitos"), ("costo", "costos"),
    ("contacto", "contactos"), ("límite", "límites"), ("cancelación", "cancelaciones"),
]  # fmt: skip
AREAS_EN = [
    "invoicing", "shipping", "returns", "warranty", "onboarding",
    "commissions", "payments", "inventory", "reports", "notifications",
]  # fmt: skip
ASPECTS_EN = ["deadlines", "requirements", "fees", "contacts", "limits", "cancellation"]


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    expected_source_id: str


def build_documents(tenant_id: str) -> list[DocumentInput]:
    docs: list[DocumentInput] = []
    for i, area in enumerate(AREAS_ES):
        for j, (singular, _) in enumerate(ASPECTS_ES):
            docs.append(
                DocumentInput(
                    tenant_id=tenant_id,
                    source_id=f"es-{i}-{j}",
                    title=f"{area} / {singular}",
                    text=(
                        f"Información oficial sobre el {singular} de {area}. "
                        f"El procedimiento de {singular} para {area} aplica en todas las regiones "
                        f"y se identifica con la referencia ES{i}{j}."
                    ),
                    language="es",
                )
            )
    for i, area in enumerate(AREAS_EN[:5]):
        for j, aspect in enumerate(ASPECTS_EN[:2]):
            docs.append(
                DocumentInput(
                    tenant_id=tenant_id,
                    source_id=f"en-{i}-{j}",
                    title=f"{area} / {aspect}",
                    text=(
                        f"Official information about {area} {aspect}. "
                        f"The {aspect} procedure for {area} applies in all regions "
                        f"and is identified by reference EN{i}{j}."
                    ),
                    language="en",
                )
            )
    return docs


def build_cases() -> list[EvalCase]:
    cases: list[EvalCase] = []
    for i, area in enumerate(AREAS_ES):
        for j, (_, plural) in enumerate(ASPECTS_ES):
            cases.append(
                EvalCase(
                    question=f"¿Cuáles son los {plural} que aplican para {area}?",
                    expected_source_id=f"es-{i}-{j}",
                )
            )
    for i, area in enumerate(AREAS_EN[:5]):
        for j, aspect in enumerate(ASPECTS_EN[:2]):
            cases.append(
                EvalCase(
                    question=f"What are the {aspect} for {area}?",
                    expected_source_id=f"en-{i}-{j}",
                )
            )
    return cases
