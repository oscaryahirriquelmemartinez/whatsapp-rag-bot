"""Dataset semántico: preguntas parafraseadas estilo WhatsApp SIN palabras clave del documento.

A diferencia de `dataset.py` (plumbing con coincidencia léxica), aquí cada pregunta usa
sinónimos, coloquialismos y errores ortográficos leves: ninguna palabra de contenido de la
pregunta aparece en su documento esperado (verificado por `content_overlap` en los tests), así
que BM25 no puede acertar y el resultado mide la calidad de los embeddings reales.

Uso: `python -m src.evals.recall --embedder real` (certificación, Recall@5 >= 0.90). Los
documentos sintéticos de `dataset.py` se ingieren también como distractores.
"""

import re
import unicodedata
from typing import Literal

from src.evals.dataset import EvalCase, build_documents
from src.schemas.retrieval import DocumentInput

_DOCS: list[tuple[str, str, str, Literal["es", "en"]]] = [
    (
        "sem-reembolso",
        "Política de reembolsos",
        "Si un producto llega defectuoso, el cliente puede solicitar la devolución del dinero "
        "dentro de los 30 días naturales posteriores a la entrega. El importe se acredita en el "
        "mismo método de pago en un plazo de 5 a 10 días hábiles.",
        "es",
    ),
    (
        "sem-envio-internacional",
        "Envíos al extranjero",
        "Realizamos entregas a Estados Unidos, Canadá y Europa. Los paquetes internacionales "
        "tardan entre 7 y 15 días y pueden generar aranceles aduanales a cargo del destinatario.",
        "es",
    ),
    (
        "sem-acceso",
        "Recuperación de acceso",
        "Para restablecer la contraseña, pulse «¿Olvidó su clave?» en la pantalla de inicio de "
        "sesión; recibirá un enlace temporal válido durante 15 minutos.",
        "es",
    ),
    (
        "sem-horario",
        "Horario de atención",
        "El equipo de soporte atiende de lunes a viernes de 9:00 a 18:00 y sábados de 10:00 a "
        "14:00, hora del centro de México.",
        "es",
    ),
    (
        "sem-factura",
        "Comprobantes fiscales",
        "La factura electrónica (CFDI) se solicita desde el portal con los datos fiscales del "
        "comprador dentro del mismo mes de la compra.",
        "es",
    ),
    (
        "sem-baja-plan",
        "Baja del plan mensual",
        "La membresía puede darse de baja en cualquier momento desde Configuración > Plan; el "
        "acceso continúa hasta el final del periodo ya pagado y no se cobran penalizaciones.",
        "es",
    ),
    (
        "sem-garantia",
        "Garantía del fabricante",
        "Los equipos electrónicos cuentan con cobertura de 12 meses contra defectos de "
        "fabricación; no incluye daños por golpes, humedad o mal uso.",
        "es",
    ),
    (
        "sem-financiamiento",
        "Financiamiento",
        "Aceptamos compras a meses sin intereses con tarjetas de crédito participantes en plazos "
        "de 3, 6 y 12 mensualidades para montos superiores a 1,500 pesos.",
        "es",
    ),
    (
        "sem-rastreo",
        "Seguimiento de paquetes",
        "El número de guía se envía por correo al despachar el pedido; con él puede consultar la "
        "ubicación del envío en la página de la paquetería.",
        "es",
    ),
    (
        "sem-domicilio",
        "Modificar domicilio de entrega",
        "La dirección puede actualizarse solo antes de que el pedido sea despachado, desde "
        "Mis pedidos > Editar.",
        "es",
    ),
    (
        "sem-lealtad",
        "Programa de lealtad",
        "Cada compra acumula puntos equivalentes al 5% del total, canjeables por descuentos en "
        "pedidos futuros; los puntos vencen a los 12 meses.",
        "es",
    ),
    (
        "sem-privacidad",
        "Privacidad",
        "Puede solicitar la eliminación de su información personal escribiendo al área de "
        "protección de datos; el trámite concluye en un máximo de 20 días hábiles.",
        "es",
    ),
    (
        "sem-sucursales",
        "Sucursales",
        "Contamos con tiendas físicas en Ciudad de México, Guadalajara y Monterrey donde puede "
        "recoger compras en línea sin costo.",
        "es",
    ),
    (
        "sem-en-refund",
        "Refund policy",
        "Damaged items can be returned within 30 days for a full credit to the original card.",
        "en",
    ),
]

# (pregunta parafraseada estilo WhatsApp, source_id esperado)
_CASES: list[tuple[str, str]] = [
    ("oye me llego roto el aparato, como hago pa q me regresen mi lana??", "sem-reembolso"),
    ("mandan cosas a otros paises? quiero pedir algo desde españa", "sem-envio-internacional"),
    ("no me acuerdo de mi password y no puedo entrar a la app ayudaaa", "sem-acceso"),
    ("a q horas abren ustedes? puedo escribirles el domingo?", "sem-horario"),
    ("nesecito el recibo con mi rfc pa deducir impuestos", "sem-factura"),
    ("como dejo de pagar la mensualidad? ya no quiero seguir suscrito", "sem-baja-plan"),
    ("se me descompuso la tele al medio año, me la arreglan gratis?", "sem-garantia"),
    ("puedo dividir el cobro en varias partes sin q me cobren extra??", "sem-financiamiento"),
    ("donde viene mi compra? kiero saber x donde anda", "sem-rastreo"),
    ("me mude de casa, puedo poner otra ubicacion pa que llegue alla?", "sem-domicilio"),
    ("q onda con las recompensas q me dan x comprar, caducan?", "sem-lealtad"),
    ("kiero q borren todo lo q tienen de mi, como le hago", "sem-privacidad"),
    ("tienen local para ir en persona a recojer lo q pedi x internet?", "sem-sucursales"),
    ("my stuff arrived broken, can i get my money back", "sem-en-refund"),
]

# Palabras funcionales ignoradas al verificar "cero coincidencia de palabras clave".
STOPWORDS = frozenset(
    "a al con de del el en la las lo los me mi para pa por q que se su sin un una y o "
    "x no le como donde puedo puede ya the to my i can get".split()
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", _fold(text)) if w not in STOPWORDS}


def content_overlap(question: str, doc: DocumentInput) -> set[str]:
    """Palabras de contenido compartidas entre pregunta y documento (debe ser vacío)."""
    return content_words(question) & content_words(f"{doc.title} {doc.text}")


def build_semantic_documents(
    tenant_id: str, *, with_distractors: bool = True
) -> list[DocumentInput]:
    docs = [
        DocumentInput(
            tenant_id=tenant_id, source_id=source, title=title, text=text, language=lang
        )
        for source, title, text, lang in _DOCS
    ]
    return [*docs, *build_documents(tenant_id)] if with_distractors else docs


def build_semantic_cases() -> list[EvalCase]:
    return [EvalCase(question=q, expected_source_id=source) for q, source in _CASES]
