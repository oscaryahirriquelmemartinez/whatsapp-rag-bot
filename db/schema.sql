CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   TEXT NOT NULL,
    source_id   TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    title       TEXT NOT NULL,
    source_uri  TEXT,
    language    TEXT NOT NULL DEFAULT 'es' CHECK (language IN ('es', 'en')),
    metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Migración idempotente para bases creadas antes de la Fase 1.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS source_id TEXT NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS idx_documents_tenant ON documents (tenant_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_tenant_source ON documents (tenant_id, source_id);

CREATE TABLE IF NOT EXISTS chunks (
    id                          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id                   TEXT NOT NULL,
    document_id                 UUID NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index                 INTEGER NOT NULL,
    content                     TEXT NOT NULL,
    language                    TEXT NOT NULL DEFAULT 'es' CHECK (language IN ('es', 'en')),
    embedding                   vector(1536),
    tsv_es                      TSVECTOR GENERATED ALWAYS AS (to_tsvector('spanish', content)) STORED,
    tsv_en                      TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    acl_groups                  TEXT[] NOT NULL DEFAULT '{}',
    is_monetization_sensitive   BOOLEAN NOT NULL DEFAULT FALSE,
    is_legal_sensitive          BOOLEAN NOT NULL DEFAULT FALSE,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks (tenant_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv_es ON chunks USING GIN (tsv_es);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv_en ON chunks USING GIN (tsv_en);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS allowed_links (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   TEXT NOT NULL,
    domain      TEXT NOT NULL,
    description TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, domain)
);

CREATE TABLE IF NOT EXISTS learning_candidates (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    question        TEXT NOT NULL,
    proposed_answer TEXT NOT NULL,
    language        TEXT NOT NULL DEFAULT 'es' CHECK (language IN ('es', 'en')),
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'rejected')),
    reviewed_by     TEXT,
    reviewed_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_learning_candidates_status
    ON learning_candidates (tenant_id, status);

CREATE TABLE IF NOT EXISTS crm_outbox (
    id              BIGSERIAL PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    event_type      TEXT NOT NULL,
    payload         JSONB NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'sent', 'failed')),
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_error      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_crm_outbox_pending
    ON crm_outbox (status, next_attempt_at);
CREATE INDEX IF NOT EXISTS idx_crm_outbox_tenant ON crm_outbox (tenant_id);
