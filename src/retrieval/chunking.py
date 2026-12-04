"""Chunking determinista: misma entrada y parámetros -> mismos chunks."""

import re

_SENTENCE_RE = re.compile(r"(?<=[.!?¿¡])\s+")


def _split_long(unit: str, max_chars: int) -> list[str]:
    """Divide una unidad más larga que `max_chars` por oraciones y, si hace falta, por palabras."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_RE.split(unit):
        for word_group in _by_words(sentence, max_chars):
            candidate = f"{current} {word_group}".strip()
            if len(candidate) <= max_chars:
                current = candidate
            else:
                pieces.append(current)
                current = word_group
    if current:
        pieces.append(current)
    return pieces


def _by_words(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    groups: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > max_chars:  # token sin espacios (URL, hash, CJK): se parte, no se pierde
            if current:
                groups.append(current)
                current = ""
            groups.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            groups.append(current)
            current = word
    if current:
        groups.append(current)
    return groups


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    cut = text[-overlap:]
    first_space = cut.find(" ")
    return cut[first_space + 1 :] if first_space != -1 else cut


def chunk_text(text: str, *, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Empaqueta párrafos en chunks de a lo sumo `max_chars` (+ `overlap` de contexto previo)."""
    if max_chars < 50:
        raise ValueError("max_chars debe ser >= 50")
    if not 0 <= overlap < max_chars // 2:
        raise ValueError("overlap debe estar entre 0 y max_chars/2")
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        normalized = " ".join(paragraph.split())
        if not normalized:
            continue
        if len(normalized) <= max_chars:
            units.append(normalized)
        else:
            units.extend(_split_long(normalized, max_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        carried = _tail(current, overlap)
        fits = carried and len(carried) + len(unit) + 2 <= max_chars
        current = f"{carried}\n\n{unit}" if fits else unit
    if current:
        chunks.append(current)
    return chunks
