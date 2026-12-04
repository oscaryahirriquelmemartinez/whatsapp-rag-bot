"""Interpretación de la respuesta del usuario a una confirmación HITL."""

import re
import unicodedata

_CONFIRM = re.compile(
    r"^(?:(?:si|yes|ok|vale)[\s,.]*)?(?:i\s+)?(?:confirmo|confirmar|confirm(?:ed)?)(?:\s+(?:la\s+)?"
    r"(?:cancelacion|cancellation|accion|action))?[\s.!]*$"
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower().strip())
    return " ".join(
        "".join(ch for ch in decomposed if not unicodedata.combining(ch)).split()
    )


def is_unambiguous_confirmation(text: str) -> bool:
    """Solo una confirmación explícita ("confirmo", "sí, confirmo", "yes, confirm") cuenta.

    "sí", "ok" o "dale" sueltos NO bastan: cualquier otra respuesta rechaza la acción.
    """
    return bool(_CONFIRM.match(_fold(text)))
