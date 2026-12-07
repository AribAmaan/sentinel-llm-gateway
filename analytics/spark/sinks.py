"""Idempotent Postgres/SQLite staging-table upsert sinks for Spark foreachBatch (Section 10.1)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from sentinel.db.store import ControlPlaneStore

_PG_MERGE_SQL: dict[str, str] = {
    "agg_minute": """
        INSERT INTO agg_minute (
            window_start, tenant_id, provider, window_end, requests,
            cost_usd, saved_usd, hit_rate, latency_p50_ms, latency_p95_ms,
            overhead_p95_ms, error_rate, tokens_in, tokens_out, fallback_count
        )
        SELECT
            window_start, tenant_id, provider, window_end, requests,
            cost_usd, saved_usd, hit_rate, latency_p50_ms, latency_p95_ms,
            overhead_p95_ms, error_rate, tokens_in, tokens_out, fallback_count
        FROM {staging}
        ON CONFLICT (window_start, tenant_id, provider) DO UPDATE SET
            window_end      = EXCLUDED.window_end,
            requests        = EXCLUDED.requests,
            cost_usd        = EXCLUDED.cost_usd,
            saved_usd       = EXCLUDED.saved_usd,
            hit_rate        = EXCLUDED.hit_rate,
            latency_p50_ms  = EXCLUDED.latency_p50_ms,
            latency_p95_ms  = EXCLUDED.latency_p95_ms,
            overhead_p95_ms = EXCLUDED.overhead_p95_ms,
            error_rate      = EXCLUDED.error_rate,
            tokens_in       = EXCLUDED.tokens_in,
            tokens_out      = EXCLUDED.tokens_out,
            fallback_count  = EXCLUDED.fallback_count;
    """,
    "agg_cache": """
        INSERT INTO agg_cache (
            window_start, tenant_id, alias, window_end, requests,
            hit_exact, hit_semantic, miss, bypass, hit_rate, saved_usd, avg_similarity
        )
        SELECT
            window_start, tenant_id, alias, window_end, requests,
            hit_exact, hit_semantic, miss, bypass, hit_rate, saved_usd, avg_similarity
        FROM {staging}
        ON CONFLICT (window_start, tenant_id, alias) DO UPDATE SET
            window_end     = EXCLUDED.window_end,
            requests       = EXCLUDED.requests,
            hit_exact      = EXCLUDED.hit_exact,
            hit_semantic   = EXCLUDED.hit_semantic,
            miss           = EXCLUDED.miss,
            bypass         = EXCLUDED.bypass,
            hit_rate       = EXCLUDED.hit_rate,
            saved_usd      = EXCLUDED.saved_usd,
            avg_similarity = EXCLUDED.avg_similarity;
    """,
    "agg_guard": """
        INSERT INTO agg_guard (
            window_start, tenant_id, flag, window_end, flag_count,
            blocked_count, avg_injection_score
        )
        SELECT
            window_start, tenant_id, flag, window_end, flag_count,
            blocked_count, avg_injection_score
        FROM {staging}
        ON CONFLICT (window_start, tenant_id, flag) DO UPDATE SET
            window_end          = EXCLUDED.window_end,
            flag_count          = EXCLUDED.flag_count,
            blocked_count       = EXCLUDED.blocked_count,
            avg_injection_score = EXCLUDED.avg_injection_score;
    """,
    "agg_experiment": """
        INSERT INTO agg_experiment (
            day, experiment_id, variant, requests, cost_usd, saved_usd,
            latency_p50_ms, latency_p95_ms, error_count, error_rate,
            guard_blocked_count, cache_hit_count
        )
        SELECT
            day, experiment_id, variant, requests, cost_usd, saved_usd,
            latency_p50_ms, latency_p95_ms, error_count, error_rate,
            guard_blocked_count, cache_hit_count
        FROM {staging}
        ON CONFLICT (day, experiment_id, variant) DO UPDATE SET
            requests            = EXCLUDED.requests,
            cost_usd            = EXCLUDED.cost_usd,
            saved_usd           = EXCLUDED.saved_usd,
            latency_p50_ms      = EXCLUDED.latency_p50_ms,
            latency_p95_ms      = EXCLUDED.latency_p95_ms,
            error_count         = EXCLUDED.error_count,
            error_rate          = EXCLUDED.error_rate,
            guard_blocked_count = EXCLUDED.guard_blocked_count,
            cache_hit_count     = EXCLUDED.cache_hit_count;
    """,
}


def merge_staging_postgres(engine: Engine, target_table: str, staging_table: str) -> None:
    """Execute atomic PostgreSQL `INSERT ... ON CONFLICT DO UPDATE` from staging table."""
    if target_table not in _PG_MERGE_SQL:
        raise ValueError(f"Unknown aggregate table: {target_table!r}")
    sql = _PG_MERGE_SQL[target_table].format(staging=staging_table)
    with engine.begin() as conn:
        conn.execute(text(sql))
        conn.execute(text(f"DROP TABLE IF EXISTS {staging_table};"))


def make_spark_foreach_batch_writer(
    *,
    table: str,
    jdbc_url: str,
    sqlalchemy_url: str,
    jdbc_user: str,
    jdbc_password: str,
) -> Any:
    """Return a PySpark `foreachBatch(df, batch_id)` callback with idempotent upsert semantics."""
    from sqlalchemy import create_engine

    engine = create_engine(sqlalchemy_url, future=True)

    def _write_batch(batch_df: Any, batch_id: int) -> None:
        if batch_df.rdd.isEmpty():
            return
        staging = f"stg_{table}_{batch_id}"
        (
            batch_df.write.format("jdbc")
            .option("url", jdbc_url)
            .option("dbtable", staging)
            .option("user", jdbc_user)
            .option("password", jdbc_password)
            .option("driver", "org.postgresql.Driver")
            .mode("overwrite")
            .save()
        )
        merge_staging_postgres(engine, table, staging)

    return _write_batch


def write_aggregates_sqlalchemy(
    store: ControlPlaneStore,
    *,
    agg_minute: list[dict[str, Any]],
    agg_cache: list[dict[str, Any]],
    agg_guard: list[dict[str, Any]],
    agg_experiment: list[dict[str, Any]],
) -> dict[str, int]:
    """Idempotent ORM upsert working identically across PostgreSQL and SQLite WAL."""
    return {
        "agg_minute": store.upsert_agg_minute(agg_minute),
        "agg_cache": store.upsert_agg_cache(agg_cache),
        "agg_guard": store.upsert_agg_guard(agg_guard),
        "agg_experiment": store.upsert_agg_experiment(agg_experiment),
    }
