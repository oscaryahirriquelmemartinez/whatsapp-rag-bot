---
globs: ["src/evals/**", "tests/**"]
---
# Rúbricas Eval-Driven Development (EDD) y SLAs

- Ningún cambio en prompts, modelos, chunking o herramientas pasa a producción sin evaluarse contra mínimo 50 casos representativos + casos borde.
- SLAs mínimos: TTFT < 1.0s (si aplica streaming), Latencia Total P95 < 5.0s (estándar) / < 20.0s (agéntico), error de esquema JSON/tool < 0.5%.
- Calidad RAG: Recall@5 >= 90%, Faithfulness >= 95%, Answer Relevance >= 90%.
- Calidad Agentes: Tool Selection >= 95%, Parameter Extraction >= 95%, máximo 5 pasos de herramienta por turno.
- Protocolo LLM-as-a-Judge: usar un modelo distinto/más capaz que el evaluado, escala binaria (PASS/FAIL) o 1-5, exigiendo justificación breve antes del veredicto estructurado.
