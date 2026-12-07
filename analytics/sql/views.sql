-- Power BI / SQL Analyst Views over Sentinel Spark Aggregates (Section 10.2)

CREATE OR REPLACE VIEW v_overview_kpis AS
SELECT
    tenant_id,
    SUM(requests)                                               AS total_requests,
    ROUND(CAST(SUM(cost_usd) AS NUMERIC), 6)                    AS total_cost_usd,
    ROUND(CAST(SUM(saved_usd) AS NUMERIC), 6)                   AS total_saved_usd,
    CASE
        WHEN SUM(cost_usd + saved_usd) > 0
        THEN ROUND(CAST(100.0 * SUM(saved_usd) / SUM(cost_usd + saved_usd) AS NUMERIC), 2)
        ELSE 0
    END                                                         AS savings_pct,
    SUM(tokens_in)                                              AS total_tokens_in,
    SUM(tokens_out)                                             AS total_tokens_out,
    SUM(fallback_count)                                         AS total_fallbacks,
    ROUND(CAST(AVG(latency_p95_ms) AS NUMERIC), 2)              AS avg_p95_latency_ms,
    ROUND(CAST(AVG(overhead_p95_ms) AS NUMERIC), 2)             AS avg_p95_overhead_ms,
    ROUND(CAST(SUM(error_rate * requests) / NULLIF(SUM(requests), 0) AS NUMERIC), 5) AS weighted_error_rate
FROM agg_minute
GROUP BY tenant_id;

CREATE OR REPLACE VIEW v_cache_roi_by_alias AS
SELECT
    tenant_id,
    alias,
    SUM(requests)                                               AS total_requests,
    SUM(hit_exact)                                              AS exact_hits,
    SUM(hit_semantic)                                           AS semantic_hits,
    SUM(miss)                                                   AS misses,
    SUM(bypass)                                                 AS bypasses,
    ROUND(CAST((SUM(hit_exact + hit_semantic) * 100.0) / NULLIF(SUM(requests), 0) AS NUMERIC), 2) AS hit_rate_pct,
    ROUND(CAST(SUM(saved_usd) AS NUMERIC), 6)                   AS saved_usd,
    ROUND(CAST(AVG(avg_similarity) AS NUMERIC), 4)              AS mean_semantic_similarity
FROM agg_cache
GROUP BY tenant_id, alias;

CREATE OR REPLACE VIEW v_security_top_flags AS
SELECT
    tenant_id,
    flag,
    SUM(flag_count)                                             AS total_flags,
    SUM(blocked_count)                                          AS total_blocked,
    ROUND(CAST(AVG(avg_injection_score) AS NUMERIC), 4)         AS mean_injection_score
FROM agg_guard
GROUP BY tenant_id, flag
ORDER BY total_flags DESC;

CREATE OR REPLACE VIEW v_provider_reliability AS
SELECT
    provider,
    SUM(requests)                                               AS total_requests,
    ROUND(CAST(SUM(error_rate * requests) / NULLIF(SUM(requests), 0) * 100.0 AS NUMERIC), 3) AS error_rate_pct,
    SUM(fallback_count)                                         AS fallback_hops,
    ROUND(CAST(AVG(latency_p50_ms) AS NUMERIC), 2)              AS avg_p50_ms,
    ROUND(CAST(AVG(latency_p95_ms) AS NUMERIC), 2)              AS avg_p95_ms
FROM agg_minute
WHERE provider <> ''
GROUP BY provider;

CREATE OR REPLACE VIEW v_experiment_summary AS
SELECT
    experiment_id,
    variant,
    SUM(requests)                                               AS total_requests,
    ROUND(CAST(SUM(cost_usd) AS NUMERIC), 6)                    AS total_cost_usd,
    ROUND(CAST(SUM(cost_usd) / NULLIF(SUM(requests), 0) AS NUMERIC), 8) AS cost_per_request_usd,
    ROUND(CAST(AVG(latency_p50_ms) AS NUMERIC), 2)              AS avg_p50_ms,
    ROUND(CAST(AVG(latency_p95_ms) AS NUMERIC), 2)              AS avg_p95_ms,
    ROUND(CAST(SUM(error_count) * 100.0 / NULLIF(SUM(requests), 0) AS NUMERIC), 3) AS error_rate_pct,
    ROUND(CAST(SUM(cache_hit_count) * 100.0 / NULLIF(SUM(requests), 0) AS NUMERIC), 2) AS cache_hit_pct
FROM agg_experiment
GROUP BY experiment_id, variant;
