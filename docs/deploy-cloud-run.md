# Despliegue en GCP Cloud Run (Sin Docker Local)

## 1. Requisitos previos
- Proyecto GCP con **Cloud Run**, **Cloud Build**, **Artifact Registry** y **Secret Manager** habilitados.
- PostgreSQL 16+ con extensión `pgvector` y esquema `db/schema.sql` aplicado (ej. Neon o Cloud SQL).
- Redis gestionado con TLS (ej. Upstash o Memorystore).
- Cuenta de observabilidad OTLP (ej. Langfuse) para `OTEL_EXPORTER_OTLP_*`.

## 2. Cargar secretos en Secret Manager
Nunca pases credenciales en `--set-env-vars` ni en Git. Crea cada secreto una vez:

~~~bash
export PROJECT_ID="tu-proyecto-gcp"
export REGION="us-central1"
export SERVICE="whatsapp-rag-bot"

for SECRET in \
  DATABASE_URL \
  REDIS_URL \
  CRM_API_TOKEN \
  INTERNAL_ALERT_SECRET \
  WHATSAPP_APP_SECRET \
  WHATSAPP_VERIFY_TOKEN \
  WHATSAPP_ACCESS_TOKEN \
  ANTHROPIC_API_KEY \
  LLM_API_KEY \
  LLM_FALLBACK_API_KEY \
  EMBEDDING_API_KEY \
  COHERE_API_KEY \
  OTEL_EXPORTER_OTLP_HEADERS; do
  gcloud secrets create "$SECRET" --replication-policy="automatic" --project="$PROJECT_ID" 2>/dev/null || true
done
~~~

Sube cada valor real con:

~~~bash
printf '%s' "VALOR_SECRETO" | gcloud secrets versions add NOMBRE_SECRETO --data-file=- --project="$PROJECT_ID"
~~~

## 3. Despliegue desde código fuente vía Cloud Build
No requiere Docker local (`--source .` construye el `Dockerfile` remotamente en Cloud Build):

~~~bash
gcloud run deploy "$SERVICE" \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --source . \
  --allow-unauthenticated \
  --min-instances=1 \
  --max-instances=10 \
  --cpu=1 \
  --memory=1Gi \
  --concurrency=20 \
  --timeout=60 \
  --no-cpu-throttling \
  --set-env-vars="^@^APP_ENV=production@SHUTDOWN_DRAIN_SECONDS=8@READINESS_TIMEOUT_SECONDS=2@TURN_BUDGET_STANDARD_SECONDS=5.0@TURN_BUDGET_AGENTIC_SECONDS=20.0@DAILY_BUDGET_USD=10@BUDGET_ALERT_THRESHOLD=0.8@OTEL_EXPORTER=otlp@OTEL_SERVICE_NAME=whatsapp-rag-bot@OTEL_EXPORTER_OTLP_ENDPOINT=[https://cloud.langfuse.com/api/public/otel@CRM_BASE_URL=https://crm.example.com@INTERNAL_ALERT_WEBHOOK_URL=https://alerts.example.com/hooks/ragbot@TENANT_BY_PHONE_NUMBER_ID=](https://cloud.langfuse.com/api/public/otel@CRM_BASE_URL=https://crm.example.com@INTERNAL_ALERT_WEBHOOK_URL=https://alerts.example.com/hooks/ragbot@TENANT_BY_PHONE_NUMBER_ID=){\"PHONE_ID\":\"tenant_prod\"}@ALLOWED_LINK_DOMAINS=[\"example.com\"]" \
  --set-secrets="DATABASE_URL=DATABASE_URL:latest,REDIS_URL=REDIS_URL:latest,CRM_API_TOKEN=CRM_API_TOKEN:latest,INTERNAL_ALERT_SECRET=INTERNAL_ALERT_SECRET:latest,WHATSAPP_APP_SECRET=WHATSAPP_APP_SECRET:latest,WHATSAPP_VERIFY_TOKEN=WHATSAPP_VERIFY_TOKEN:latest,WHATSAPP_ACCESS_TOKEN=WHATSAPP_ACCESS_TOKEN:latest,ANTHROPIC_API_KEY=ANTHROPIC_API_KEY:latest,LLM_FALLBACK_API_KEY=LLM_FALLBACK_API_KEY:latest,EMBEDDING_API_KEY=EMBEDDING_API_KEY:latest,OTEL_EXPORTER_OTLP_HEADERS=OTEL_EXPORTER_OTLP_HEADERS:latest"
~~~

*(Ajusta `LLM_PROVIDER`, `LLM_MODEL`, `LLM_FALLBACK_PROVIDER`, `LLM_FALLBACK_MODEL` y `LLM_EXTRA_PRICES_PER_MTOK` según tu par cross-provider en `.env.prod.example`.)*

## 4. Probes de salud (separados)
- **Startup probe:** `HTTP GET /readyz` (valida PostgreSQL + Redis antes de recibir tráfico).
- **Liveness probe:** `HTTP GET /healthz` (solo event loop; evita reinicios en cascada ante micro-cortes de DB/Redis).

## 5. Verificación post-despliegue y Webhook de Meta

~~~bash
SERVICE_URL="$(gcloud run services describe "$SERVICE" --region="$REGION" --project="$PROJECT_ID" --format='value(status.url)')"
curl -fsS "$SERVICE_URL/healthz"
curl -fsS "$SERVICE_URL/readyz"
~~~

Registra en Meta Developers:
- **Callback URL:** `${SERVICE_URL}/webhook`
- **Verify Token:** mismo valor guardado en `WHATSAPP_VERIFY_TOKEN`
- **Suscripción:** campo `messages`
