-- Sentinel Analytics Aggregate DDL & Idempotent Upsert Statements (Section 10.2)
-- Works on PostgreSQL 15+ (Staging table + INSERT ... ON CONFLICT DO UPDATE pattern used by Spark foreachBatch).

CREATE TABLE IF NOT EXISTS agg_minute (
    window_start    TIMESTAMPTZ NOT NULL,
    tenant_id       VARCHAR(64) NOT NULL,
    provider        VARCHAR(64) NOT NULL,
    window_end      TIMESTAMPTZ NOT NULL,
    requests        INTEGER     NOT NULL DEFAULT 0,
    cost_usd        DOUBLE PRECISION NOT NULL DEFAULT 0,
    saved_usd       DOUBLE PRECISION NOT NULL DEFAULT 0,
    hit_rate        DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_p50_ms  DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_p95_ms  DOUBLE PRECISION NOT NULL DEFAULT 0,
    overhead_p95_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    error_rate      DOUBLE PRECISION NOT NULL DEFAULT 0,
    tokens_in       INTEGER     NOT NULL DEFAULT 0,
    tokens_out      INTEGER     NOT NULL DEFAULT 0,
    fallback_count  INTEGER     NOT NULL DEFAULT 0,
    PRIMARY KEY (window_start, tenant_id, provider)
);

CREATE TABLE IF NOT EXISTS agg_cache (
    window_start    TIMESTAMPTZ NOT NULL,
    tenant_id       VARCHAR(64) NOT NULL,
    alias           VARCHAR(128) NOT NULL,
    window_end      TIMESTAMPTZ NOT NULL,
    requests        INTEGER     NOT NULL DEFAULT 0,
    hit_exact       INTEGER     NOT NULL DEFAULT 0,
    hit_semantic    INTEGER     NOT NULL DEFAULT 0,
    miss            INTEGER     NOT NULL DEFAULT 0,
    bypass          INTEGER     NOT NULL DEFAULT 0,
    hit_rate        DOUBLE PRECISION NOT NULL DEFAULT 0,
    saved_usd       DOUBLE PRECISION NOT NULL DEFAULT 0,
    avg_similarity  DOUBLE PRECISION NULL,
    PRIMARY KEY (window_start, tenant_id, alias)
);

CREATE TABLE IF NOT EXISTS agg_guard (
    window_start        TIMESTAMPTZ NOT NULL,
    tenant_id           VARCHAR(64) NOT NULL,
    flag                VARCHAR(128) NOT NULL,
    window_end          TIMESTAMPTZ NOT NULL,
    flag_count          INTEGER     NOT NULL DEFAULT 0,
    blocked_count       INTEGER     NOT NULL DEFAULT 0,
    avg_injection_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    PRIMARY KEY (window_start, tenant_id, flag)
);

CREATE TABLE IF NOT EXISTS agg_experiment (
    day                 DATE        NOT NULL,
    experiment_id       VARCHAR(64) NOT NULL,
    variant             VARCHAR(64) NOT NULL,
    requests            INTEGER     NOT NULL DEFAULT 0,
    cost_usd            DOUBLE PRECISION NOT NULL DEFAULT 0,
    saved_usd           DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_p50_ms      DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_p95_ms      DOUBLE PRECISION NOT NULL DEFAULT 0,
    error_count         INTEGER     NOT NULL DEFAULT 0,
    error_rate          DOUBLE PRECISION NOT NULL DEFAULT 0,
    guard_blocked_count INTEGER     NOT NULL DEFAULT 0,
    cache_hit_count     INTEGER     NOT NULL DEFAULT 0,
    PRIMARY KEY (day, experiment_id, variant)
);

CREATE INDEX IF NOT EXISTS ix_agg_minute_tenant_win ON agg_minute (tenant_id, window_start DESC);
CREATE INDEX IF NOT EXISTS ix_agg_cache_tenant_win  ON agg_cache  (tenant_id, window_start DESC);
CREATE INDEX IF NOT EXISTS ix_agg_guard_flag_win    ON agg_guard  (flag, window_start DESC);
