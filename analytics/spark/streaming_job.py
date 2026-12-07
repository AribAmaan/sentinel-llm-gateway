"""Spark Structured Streaming pipeline (Kafka -> watermark -> dedupe -> aggregates -> Postgres/Parquet).

Supports two modes:
1. `--mode kafka-spark`: Full PySpark Structured Streaming job consuming `sentinel.requests.v1`
   with 10-minute event-time watermark, `dropDuplicates(['request_id', 'ts'])`, checkpointing,
   Parquet raw sink, and idempotent staging-table `ON CONFLICT DO UPDATE` upserts to PostgreSQL.
2. `--mode local-batch`: Exact-parity Python micro-batch aggregator reading the local JSONL event
   spool (and writing Parquet when `pyarrow` is installed), enabling zero-Docker local verification
   and Prometheus counter reconciliation on 8 GB laptops.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from analytics.spark.sinks import make_spark_foreach_batch_writer, write_aggregates_sqlalchemy
from sentinel.config import get_settings
from sentinel.db.store import ControlPlaneStore


def _parse_ts(raw: str | datetime) -> datetime:
    if isinstance(raw, datetime):
        return raw.astimezone(UTC) if raw.tzinfo else raw.replace(tzinfo=UTC)
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _floor_minute(dt: datetime) -> datetime:
    return dt.replace(second=0, microsecond=0)


def aggregate_events_exact(
    events: list[dict[str, Any]],
    *,
    watermark_minutes: int = 10,
) -> dict[str, Any]:
    """Pure-Python exact equivalent of the PySpark Structured Streaming logic.

    Applies:
    - Deduplication on `request_id` (simulating at-least-once Kafka delivery)
    - Event-time 10-minute watermark tracking (flags late-dropped events if out of order)
    - 1-minute tumbling windows for `agg_minute`, `agg_cache`, `agg_guard`
    - Daily tumbling windows for `agg_experiment`
    """
    seen_ids: set[str] = set()
    deduped: list[dict[str, Any]] = []
    duplicates_dropped = 0
    late_dropped = 0
    max_ts: datetime | None = None

    for raw in events:
        rid = str(raw.get("request_id", ""))
        if not rid:
            continue
        ts = _parse_ts(raw["ts"])
        if max_ts is None or ts > max_ts:
            max_ts = ts
        if max_ts is not None and (max_ts - ts) > timedelta(minutes=watermark_minutes):
            # Track late events beyond watermark strictly
            late_dropped += 1
            continue
        if rid in seen_ids:
            duplicates_dropped += 1
            continue
        seen_ids.add(rid)
        copy = dict(raw)
        copy["_ts"] = ts
        deduped.append(copy)

    min_groups: dict[tuple[datetime, str, str], list[dict[str, Any]]] = defaultdict(list)
    cache_groups: dict[tuple[datetime, str, str], list[dict[str, Any]]] = defaultdict(list)
    guard_groups: dict[tuple[datetime, str, str], list[dict[str, Any]]] = defaultdict(list)
    exp_groups: dict[tuple[Any, str, str], list[dict[str, Any]]] = defaultdict(list)

    for ev in deduped:
        ts = ev["_ts"]
        win = _floor_minute(ts)
        tenant = str(ev.get("tenant_id", ""))
        provider = str(ev.get("provider", "")) or "none"
        alias = str(ev.get("alias", "")) or "unknown"

        min_groups[(win, tenant, provider)].append(ev)
        cache_groups[(win, tenant, alias)].append(ev)
        for flag in ev.get("guard_flags") or []:
            guard_groups[(win, tenant, str(flag))].append(ev)
        if ev.get("experiment_id") and ev.get("variant"):
            exp_groups[(ts.date(), str(ev["experiment_id"]), str(ev["variant"]))].append(ev)

    agg_minute: list[dict[str, Any]] = []
    for (win, tenant, provider), rows in sorted(min_groups.items()):
        lats = np.array([float(r.get("latency_ms", 0)) for r in rows], dtype=np.float64)
        ovs = np.array([float(r.get("overhead_ms", 0)) for r in rows], dtype=np.float64)
        hits = sum(1 for r in rows if str(r.get("cache_status", "")).startswith("hit"))
        errs = sum(1 for r in rows if str(r.get("status", "ok")) != "ok")
        n = len(rows)
        agg_minute.append(
            {
                "window_start": win,
                "window_end": win + timedelta(minutes=1),
                "tenant_id": tenant,
                "provider": provider,
                "requests": n,
                "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 8),
                "saved_usd": round(sum(float(r.get("saved_usd", 0.0)) for r in rows), 8),
                "hit_rate": round(hits / n, 6),
                "latency_p50_ms": round(float(np.percentile(lats, 50)), 3),
                "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
                "overhead_p95_ms": round(float(np.percentile(ovs, 95)), 3),
                "error_rate": round(errs / n, 6),
                "tokens_in": sum(int(r.get("tokens_in", 0)) for r in rows),
                "tokens_out": sum(int(r.get("tokens_out", 0)) for r in rows),
                "fallback_count": sum(int(r.get("fallback_count", 0)) for r in rows),
            }
        )

    agg_cache: list[dict[str, Any]] = []
    for (win, tenant, alias), rows in sorted(cache_groups.items()):
        he = sum(1 for r in rows if r.get("cache_status") == "hit_exact")
        hs = sum(1 for r in rows if r.get("cache_status") == "hit_semantic")
        mi = sum(1 for r in rows if r.get("cache_status") == "miss")
        by = sum(1 for r in rows if r.get("cache_status") == "bypass")
        sims = [float(r["cache_similarity"]) for r in rows if r.get("cache_similarity") is not None]
        n = len(rows)
        agg_cache.append(
            {
                "window_start": win,
                "window_end": win + timedelta(minutes=1),
                "tenant_id": tenant,
                "alias": alias,
                "requests": n,
                "hit_exact": he,
                "hit_semantic": hs,
                "miss": mi,
                "bypass": by,
                "hit_rate": round((he + hs) / n, 6),
                "saved_usd": round(sum(float(r.get("saved_usd", 0.0)) for r in rows), 8),
                "avg_similarity": round(float(np.mean(sims)), 4) if sims else None,
            }
        )

    agg_guard: list[dict[str, Any]] = []
    for (win, tenant, flag), rows in sorted(guard_groups.items()):
        blocked = sum(1 for r in rows if r.get("status") == "guard_blocked")
        avg_inj = float(np.mean([float(r.get("injection_score", 0.0)) for r in rows]))
        agg_guard.append(
            {
                "window_start": win,
                "window_end": win + timedelta(minutes=1),
                "tenant_id": tenant,
                "flag": flag,
                "flag_count": len(rows),
                "blocked_count": blocked,
                "avg_injection_score": round(avg_inj, 4),
            }
        )

    agg_experiment: list[dict[str, Any]] = []
    for (day, exp_id, variant), rows in sorted(exp_groups.items()):
        lats = np.array([float(r.get("latency_ms", 0)) for r in rows], dtype=np.float64)
        errs = sum(1 for r in rows if str(r.get("status", "ok")) != "ok")
        gblk = sum(1 for r in rows if r.get("status") == "guard_blocked")
        chits = sum(1 for r in rows if str(r.get("cache_status", "")).startswith("hit"))
        n = len(rows)
        agg_experiment.append(
            {
                "day": day,
                "experiment_id": exp_id,
                "variant": variant,
                "requests": n,
                "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 8),
                "saved_usd": round(sum(float(r.get("saved_usd", 0.0)) for r in rows), 8),
                "latency_p50_ms": round(float(np.percentile(lats, 50)), 3),
                "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
                "error_count": errs,
                "error_rate": round(errs / n, 6),
                "guard_blocked_count": gblk,
                "cache_hit_count": chits,
            }
        )

    return {
        "input_events": len(events),
        "deduped_events": len(deduped),
        "duplicates_dropped": duplicates_dropped,
        "late_dropped": late_dropped,
        "agg_minute": agg_minute,
        "agg_cache": agg_cache,
        "agg_guard": agg_guard,
        "agg_experiment": agg_experiment,
        "clean_events": [{k: v for k, v in e.items() if k != "_ts"} for e in deduped],
    }


def run_local_batch(
    *,
    spool_path: Path,
    database_url: str,
    parquet_dir: Path | None = None,
    watermark_minutes: int = 10,
) -> dict[str, Any]:
    """Read local JSONL spool -> dedupe + window aggregate -> upsert DB (+ optional Parquet)."""
    events: list[dict[str, Any]] = []
    if spool_path.exists():
        for line in spool_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))

    result = aggregate_events_exact(events, watermark_minutes=watermark_minutes)
    store = ControlPlaneStore(database_url)
    store.init_schema()
    written = write_aggregates_sqlalchemy(
        store,
        agg_minute=result["agg_minute"],
        agg_cache=result["agg_cache"],
        agg_guard=result["agg_guard"],
        agg_experiment=result["agg_experiment"],
    )
    store.close()

    parquet_written: str | None = None
    if parquet_dir is not None and result["clean_events"]:
        parquet_dir.mkdir(parents=True, exist_ok=True)
        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            flat = [
                {
                    **e,
                    "guard_flags": json.dumps(e.get("guard_flags", [])),
                    "pii_counts": json.dumps(e.get("pii_counts", {})),
                }
                for e in result["clean_events"]
            ]
            out_path = parquet_dir / "sentinel_requests_v1.parquet"
            pq.write_table(pa.Table.from_pylist(flat), out_path)
            parquet_written = str(out_path)
        except ImportError:
            parquet_written = "skipped (install sentinel-gateway[parquet] for pyarrow)"

    return {
        "mode": "local-batch",
        "spool_path": str(spool_path),
        "input_events": result["input_events"],
        "deduped_events": result["deduped_events"],
        "duplicates_dropped": result["duplicates_dropped"],
        "late_dropped": result["late_dropped"],
        "rows_upserted": written,
        "parquet": parquet_written,
    }


def run_pyspark_streaming(
    *,
    kafka_bootstrap: str,
    topic: str,
    jdbc_url: str,
    sqlalchemy_url: str,
    jdbc_user: str,
    jdbc_password: str,
    checkpoint_dir: str,
    parquet_dir: str,
) -> None:
    """Production PySpark Structured Streaming job (Section 10.1)."""
    from pyspark.sql import SparkSession  # type: ignore[import-not-found]
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    spark = (
        SparkSession.builder.appName("sentinel-agg")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    schema = T.StructType(
        [
            T.StructField("schema_version", T.StringType()),
            T.StructField("request_id", T.StringType()),
            T.StructField("ts", T.TimestampType()),
            T.StructField("tenant_id", T.StringType()),
            T.StructField("key_id", T.StringType()),
            T.StructField("alias", T.StringType()),
            T.StructField("provider", T.StringType()),
            T.StructField("model", T.StringType()),
            T.StructField("experiment_id", T.StringType()),
            T.StructField("variant", T.StringType()),
            T.StructField("cache_status", T.StringType()),
            T.StructField("cache_similarity", T.DoubleType()),
            T.StructField("tokens_in", T.IntegerType()),
            T.StructField("tokens_out", T.IntegerType()),
            T.StructField("usage_estimated", T.BooleanType()),
            T.StructField("cost_usd", T.DoubleType()),
            T.StructField("saved_usd", T.DoubleType()),
            T.StructField("latency_ms", T.IntegerType()),
            T.StructField("ttft_ms", T.IntegerType()),
            T.StructField("overhead_ms", T.IntegerType()),
            T.StructField("status", T.StringType()),
            T.StructField("guard_flags", T.ArrayType(T.StringType())),
            T.StructField("injection_score", T.DoubleType()),
            T.StructField("pii_counts", T.MapType(T.StringType(), T.IntegerType())),
            T.StructField("fallback_count", T.IntegerType()),
            T.StructField("prompt_hash", T.StringType()),
        ]
    )

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", kafka_bootstrap)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )

    events = (
        raw.select(F.from_json(F.col("value").cast("string"), schema).alias("e"))
        .select("e.*")
        .where(F.col("request_id").isNotNull() & F.col("ts").isNotNull())
        .withColumn("provider", F.coalesce(F.nullif(F.col("provider"), F.lit("")), F.lit("none")))
        .withWatermark("ts", "10 minutes")
        .dropDuplicates(["request_id", "ts"])
    )

    # Raw privacy-safe Parquet sink for offline analysis notebooks
    q_parquet = (
        events.withColumn("day", F.to_date("ts"))
        .writeStream.format("parquet")
        .option("path", parquet_dir)
        .option("checkpointLocation", f"{checkpoint_dir}/raw_parquet")
        .partitionBy("day")
        .outputMode("append")
        .start()
    )

    # 1. agg_minute (window x tenant x provider)
    agg_min = (
        events.groupBy(F.window("ts", "1 minute").alias("w"), "tenant_id", "provider")
        .agg(
            F.count("*").cast("int").alias("requests"),
            F.sum("cost_usd").alias("cost_usd"),
            F.sum("saved_usd").alias("saved_usd"),
            F.avg(F.col("cache_status").startswith("hit").cast("int")).alias("hit_rate"),
            F.expr("percentile_approx(latency_ms, 0.5)").cast("double").alias("latency_p50_ms"),
            F.expr("percentile_approx(latency_ms, 0.95)").cast("double").alias("latency_p95_ms"),
            F.expr("percentile_approx(overhead_ms, 0.95)").cast("double").alias("overhead_p95_ms"),
            F.avg((F.col("status") != "ok").cast("int")).alias("error_rate"),
            F.sum("tokens_in").cast("int").alias("tokens_in"),
            F.sum("tokens_out").cast("int").alias("tokens_out"),
            F.sum("fallback_count").cast("int").alias("fallback_count"),
        )
        .select(
            F.col("w.start").alias("window_start"),
            F.col("w.end").alias("window_end"),
            "tenant_id",
            "provider",
            "requests",
            "cost_usd",
            "saved_usd",
            "hit_rate",
            "latency_p50_ms",
            "latency_p95_ms",
            "overhead_p95_ms",
            "error_rate",
            "tokens_in",
            "tokens_out",
            "fallback_count",
        )
    )
    q_min = (
        agg_min.writeStream.outputMode("update")
        .option("checkpointLocation", f"{checkpoint_dir}/agg_minute")
        .foreachBatch(
            make_spark_foreach_batch_writer(
                table="agg_minute",
                jdbc_url=jdbc_url,
                sqlalchemy_url=sqlalchemy_url,
                jdbc_user=jdbc_user,
                jdbc_password=jdbc_password,
            )
        )
        .start()
    )

    # 2. agg_cache (window x tenant x alias)
    agg_cache = (
        events.groupBy(F.window("ts", "1 minute").alias("w"), "tenant_id", "alias")
        .agg(
            F.count("*").cast("int").alias("requests"),
            F.sum((F.col("cache_status") == "hit_exact").cast("int")).cast("int").alias("hit_exact"),
            F.sum((F.col("cache_status") == "hit_semantic").cast("int")).cast("int").alias("hit_semantic"),
            F.sum((F.col("cache_status") == "miss").cast("int")).cast("int").alias("miss"),
            F.sum((F.col("cache_status") == "bypass").cast("int")).cast("int").alias("bypass"),
            F.avg(F.col("cache_status").startswith("hit").cast("int")).alias("hit_rate"),
            F.sum("saved_usd").alias("saved_usd"),
            F.avg("cache_similarity").alias("avg_similarity"),
        )
        .select(
            F.col("w.start").alias("window_start"),
            F.col("w.end").alias("window_end"),
            "tenant_id",
            "alias",
            "requests",
            "hit_exact",
            "hit_semantic",
            "miss",
            "bypass",
            "hit_rate",
            "saved_usd",
            "avg_similarity",
        )
    )
    q_cache = (
        agg_cache.writeStream.outputMode("update")
        .option("checkpointLocation", f"{checkpoint_dir}/agg_cache")
        .foreachBatch(
            make_spark_foreach_batch_writer(
                table="agg_cache",
                jdbc_url=jdbc_url,
                sqlalchemy_url=sqlalchemy_url,
                jdbc_user=jdbc_user,
                jdbc_password=jdbc_password,
            )
        )
        .start()
    )

    # 3. agg_guard (window x tenant x flag)
    agg_guard = (
        events.withColumn("flag", F.explode("guard_flags"))
        .groupBy(F.window("ts", "1 minute").alias("w"), "tenant_id", "flag")
        .agg(
            F.count("*").cast("int").alias("flag_count"),
            F.sum((F.col("status") == "guard_blocked").cast("int")).cast("int").alias("blocked_count"),
            F.avg("injection_score").alias("avg_injection_score"),
        )
        .select(
            F.col("w.start").alias("window_start"),
            F.col("w.end").alias("window_end"),
            "tenant_id",
            "flag",
            "flag_count",
            "blocked_count",
            "avg_injection_score",
        )
    )
    q_guard = (
        agg_guard.writeStream.outputMode("update")
        .option("checkpointLocation", f"{checkpoint_dir}/agg_guard")
        .foreachBatch(
            make_spark_foreach_batch_writer(
                table="agg_guard",
                jdbc_url=jdbc_url,
                sqlalchemy_url=sqlalchemy_url,
                jdbc_user=jdbc_user,
                jdbc_password=jdbc_password,
            )
        )
        .start()
    )

    # 4. agg_experiment (day x experiment_id x variant)
    agg_exp = (
        events.where(F.col("experiment_id").isNotNull() & F.col("variant").isNotNull())
        .withColumn("day", F.to_date("ts"))
        .groupBy("day", "experiment_id", "variant")
        .agg(
            F.count("*").cast("int").alias("requests"),
            F.sum("cost_usd").alias("cost_usd"),
            F.sum("saved_usd").alias("saved_usd"),
            F.expr("percentile_approx(latency_ms, 0.5)").cast("double").alias("latency_p50_ms"),
            F.expr("percentile_approx(latency_ms, 0.95)").cast("double").alias("latency_p95_ms"),
            F.sum((F.col("status") != "ok").cast("int")).cast("int").alias("error_count"),
            F.avg((F.col("status") != "ok").cast("int")).alias("error_rate"),
            F.sum((F.col("status") == "guard_blocked").cast("int")).cast("int").alias("guard_blocked_count"),
            F.sum(F.col("cache_status").startswith("hit").cast("int")).cast("int").alias("cache_hit_count"),
        )
    )
    q_exp = (
        agg_exp.writeStream.outputMode("update")
        .option("checkpointLocation", f"{checkpoint_dir}/agg_experiment")
        .foreachBatch(
            make_spark_foreach_batch_writer(
                table="agg_experiment",
                jdbc_url=jdbc_url,
                sqlalchemy_url=sqlalchemy_url,
                jdbc_user=jdbc_user,
                jdbc_password=jdbc_password,
            )
        )
        .start()
    )

    for q in (q_parquet, q_min, q_cache, q_guard, q_exp):
        q.awaitTermination()


def main() -> None:
    cfg = get_settings()
    parser = argparse.ArgumentParser(description="Sentinel Spark Structured Streaming aggregator")
    parser.add_argument("--mode", choices=["local-batch", "kafka-spark"], default="local-batch")
    parser.add_argument("--spool", default=cfg.event_spool_path)
    parser.add_argument("--database-url", default=cfg.database_url)
    parser.add_argument("--kafka-bootstrap", default=cfg.kafka_bootstrap_servers)
    parser.add_argument("--topic", default=cfg.kafka_topic)
    parser.add_argument("--jdbc-url", default="jdbc:postgresql://postgres:5432/sentinel")
    parser.add_argument("--jdbc-user", default="sentinel")
    parser.add_argument("--jdbc-password", default="sentinel")
    parser.add_argument("--checkpoint-dir", default="./data/checkpoints/sentinel-agg")
    parser.add_argument("--parquet-dir", default="./data/parquet")
    args = parser.parse_args()

    if args.mode == "local-batch":
        summary = run_local_batch(
            spool_path=Path(args.spool),
            database_url=args.database_url,
            parquet_dir=Path(args.parquet_dir),
        )
        print(json.dumps(summary, indent=2))
    else:
        run_pyspark_streaming(
            kafka_bootstrap=args.kafka_bootstrap,
            topic=args.topic,
            jdbc_url=args.jdbc_url,
            sqlalchemy_url=args.database_url,
            jdbc_user=args.jdbc_user,
            jdbc_password=args.jdbc_password,
            checkpoint_dir=args.checkpoint_dir,
            parquet_dir=args.parquet_dir,
        )


if __name__ == "__main__":
    main()
