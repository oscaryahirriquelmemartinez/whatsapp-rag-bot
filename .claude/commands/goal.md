# Ejecución Dirigida por Metas (/goal)

Meta solicitada: $ARGUMENTS

Sigue estrictamente estos pasos:
1. Lee `CLAUDE.md` y solo los archivos relevantes (si superan 300 líneas, lee por rangos).
2. Confirma con `git branch --show-current` que NO estás en `main`. Si estás en `main`, crea primero una rama `feat/<slug>`.
3. Define primero los contratos Pydantic v2 (`src/schemas/`) y los tests (`tests/`).
4. Implementa el código modular cumpliendo tipado estático, asincronía, timeouts, retries y seguridad.
5. Ejecuta `make verify`. Si falla, corrige el error real y reintenta (máximo 6 intentos; si falla al 6to intento, detente y explica el bloqueo sin hacer trampa en los tests).
6. Reporta en español simple: archivos creados/modificados y el resultado literal de `make verify`.
