# AGENTS.md — Reglas Core de Ingeniería IA

## Stack y Comandos
- Python 3.11+ gestionado exclusivamente con `uv`.
- Backend: FastAPI + Pydantic v2 + clientes 100% asíncronos (`httpx.AsyncClient`, SDKs async).
- Base de datos: PostgreSQL + `pgvector` (búsqueda híbrida BM25 + vectorial) y caché/estado en Redis.
- Orquestación: SDKs nativos + PydanticAI/Instructor; usar LangGraph solo cuando existan ciclos o estado persistente.
- Observabilidad: OpenTelemetry + Langfuse + logs JSON estructurados.
- Verificación obligatoria antes de terminar cualquier tarea: `make verify`.

## Estructura Modular Obligatoria
- `src/agents/`: flujos, prompts y estado.
- `src/tools/`: herramientas tipadas con esquemas estrictos.
- `src/retrieval/`: ingesta, chunking, búsqueda híbrida y reranking.
- `src/schemas/`: contratos Pydantic v2 de entrada y salida.
- `src/evals/`: datasets, métricas deterministas y jueces LLM.
- `src/observability/`: logging JSON y trazas OpenTelemetry/Langfuse.

## Reglas No Negociables
1. Tipado estático completo (`mypy --strict src` o `pyright` con 0 errores).
2. Validar TODA frontera de LLM y herramienta con Pydantic v2 (`extra="forbid"`).
3. Toda llamada a LLM/API lleva `timeout` explícito, `max_tokens`, retries con backoff exponencial + jitter (máx. 3 intentos, solo HTTP 429/500/502/503/504) y modelo fallback en rutas críticas.
4. CERO secretos hardcodeados en código ni en Git; leer todo por variables de entorno (`pydantic-settings`).
5. No modificar `Makefile` ni relajar reglas de linter/tipos/tests para forzar verde.
6. Nunca hacer push directo a `main`; trabajar siempre en ramas `feat/*` o `fix/*`.
7. Reportes para mí en español simple: explica qué archivos creaste y muestra la salida real de `make verify`.
