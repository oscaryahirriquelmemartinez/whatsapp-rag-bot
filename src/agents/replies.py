"""Respuestas plantilla (ES/EN) para turnos con herramientas: sin LLM, sin riesgo de fuga."""

from datetime import datetime

from src.agents.schedule import SUPPORT_TZ
from src.schemas.tools import Lang, ToolResult


def _when(iso: str, lang: Lang) -> str:
    local = datetime.fromisoformat(iso).astimezone(SUPPORT_TZ)
    return local.strftime("%d/%m %H:%M") if lang == "es" else local.strftime("%b %d, %H:%M")


def _clip(value: object, limit: int = 64) -> str:
    """Datos del CRM mostrados al usuario: sin saltos de línea ni longitudes arbitrarias."""
    return " ".join(str(value).split())[:limit]


def render_tool_result(result: ToolResult, lang: Lang) -> str:
    es = lang == "es"
    data = result.data
    if result.status == "error":
        return (
            "No pude completar esa consulta ahora mismo."
            if es
            else "I couldn't complete that request right now."
        )
    if result.tool == "check_business_hours":
        if data.get("human_available"):
            return (
                "Nuestro equipo humano está disponible ahora (L-V, 09:00-18:00, Ciudad de México)."
                if es
                else "Our human team is available now (Mon-Fri, 9:00-18:00 Mexico City time)."
            )
        when = _when(str(data.get("next_open")), lang)
        return (
            f"Ahora estamos fuera de horario humano; reabrimos el {when} (hora CDMX). "
            "El asistente sigue disponible 24/7."
            if es
            else f"Human support is closed; we reopen on {when} (Mexico City time). "
            "The assistant is available 24/7."
        )
    if result.tool == "crm_lookup":
        if not data.get("found"):
            return (
                "No encontré un registro asociado a tu número."
                if es
                else "I couldn't find a record linked to your number."
            )
        order = _clip(data["numero_de_pedido"]) if data.get("numero_de_pedido") else None
        name = _clip(data["nombre"]) if data.get("nombre") else None
        if es:
            return f"Encontré tu registro{f', {name}' if name else ''}." + (
                f" Tu pedido registrado es {order}." if order else ""
            )
        return f"I found your record{f', {name}' if name else ''}." + (
            f" Your order on file is {order}." if order else ""
        )
    if result.tool == "crm_create_ticket":
        ticket = _clip(data.get("ticket_id"))
        return f"Creé el ticket {ticket}." if es else f"I created ticket {ticket}."
    if result.tool == "crm_cancel_order":
        order = _clip(data.get("order_id"))
        return f"Tu pedido {order} fue cancelado." if es else f"Your order {order} was cancelled."
    return ""  # search_knowledge: nunca se muestra crudo; las respuestas RAG pasan por validación


def confirmation_prompt(tool_label: str, ttl_seconds: int, lang: Lang) -> str:
    minutes = max(ttl_seconds // 60, 1)
    if lang == "es":
        return (
            f"Voy a {tool_label}. Esta acción no se puede deshacer. "
            f"Responde CONFIRMO para continuar; cualquier otra respuesta la cancela. "
            f"(Vence en {minutes} min.)"
        )
    return (
        f"I'm about to {tool_label}. This cannot be undone. "
        f"Reply CONFIRM to proceed; any other reply cancels it. (Expires in {minutes} min.)"
    )


def cancelled_notice(lang: Lang) -> str:
    return (
        "Cancelé la acción pendiente. No se realizó ningún cambio."
        if lang == "es"
        else "I cancelled the pending action. No changes were made."
    )


def ask_order_number(lang: Lang) -> str:
    return (
        "¿Cuál es el número del pedido que quieres cancelar? (por ejemplo A-1234)"
        if lang == "es"
        else "What is the order number you want to cancel? (for example A-1234)"
    )
