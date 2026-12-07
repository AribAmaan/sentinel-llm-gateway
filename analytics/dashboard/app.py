"""Sentinel 5-Page Streamlit Analytics Dashboard (Section 10.2).

Run: `streamlit run analytics/dashboard/app.py --server.port 8501`
Reads from PostgreSQL/SQLite Spark aggregate tables (`agg_minute`, `agg_cache`, `agg_guard`, `agg_experiment`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from sentinel.db.store import ControlPlaneStore

st.set_page_config(
    page_title="Sentinel LLM Gateway — Analytics",
    page_icon="🛡️",
    layout="wide",
)

@st.cache_resource
def _get_store(db_url: str) -> ControlPlaneStore:
    s = ControlPlaneStore(db_url)
    s.init_schema()
    return s


DB_URL = os.getenv("SENTINEL_DATABASE_URL", "sqlite:///./data/runtime/sentinel.db")
store = _get_store(DB_URL)

st.sidebar.title("Sentinel Gateway")
st.sidebar.caption("FinOps · Guardrails · Semantic Cache · Reliability · A/B Experiments")
page = st.sidebar.radio(
    "Dashboard Page",
    ["1. Overview", "2. Cost & Cache", "3. Security & Red-Team", "4. Reliability", "5. A/B Experiments"],
)


def _df_minute() -> pd.DataFrame:
    rows = store.fetch_agg_minute(limit=2000)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "window_start": r.window_start,
                "tenant_id": r.tenant_id,
                "provider": r.provider,
                "requests": r.requests,
                "cost_usd": r.cost_usd,
                "saved_usd": r.saved_usd,
                "hit_rate": r.hit_rate,
                "latency_p50_ms": r.latency_p50_ms,
                "latency_p95_ms": r.latency_p95_ms,
                "overhead_p95_ms": r.overhead_p95_ms,
                "error_rate": r.error_rate,
                "tokens_in": r.tokens_in,
                "tokens_out": r.tokens_out,
                "fallback_count": r.fallback_count,
            }
            for r in rows
        ]
    )


def _load_json(rel: str) -> dict | None:
    p = Path(rel)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


if page == "1. Overview":
    st.title("Overview — Sentinel LLM Gateway")
    df = _df_minute()
    if df.empty:
        st.info("No Spark aggregate rows yet. Run `make dogfood && make spark-batch` to populate.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Requests", f"{int(df['requests'].sum()):,}")
        c2.metric("Billed Cost (USD)", f"${df['cost_usd'].sum():.6f}")
        c3.metric("Saved by Cache", f"${df['saved_usd'].sum():.6f}")
        c4.metric("Avg p95 Latency", f"{df['latency_p95_ms'].mean():.1f} ms")
        weighted_err = (df["error_rate"] * df["requests"]).sum() / max(1, df["requests"].sum())
        c5.metric("Error / Block Rate", f"{weighted_err * 100:.2f}%")
        st.subheader("Requests by Tenant & Provider")
        st.bar_chart(df.groupby("provider")["requests"].sum())
        st.dataframe(df.sort_values("window_start", ascending=False), use_container_width=True)

elif page == "2. Cost & Cache":
    st.title("Cost & Guarded Semantic Cache")
    rows = store.fetch_agg_cache(limit=2000)
    if not rows:
        st.info("No `agg_cache` rows yet. Run `make spark-batch`.")
    else:
        dfc = pd.DataFrame(
            [
                {
                    "window_start": r.window_start,
                    "tenant_id": r.tenant_id,
                    "alias": r.alias,
                    "requests": r.requests,
                    "hit_exact": r.hit_exact,
                    "hit_semantic": r.hit_semantic,
                    "miss": r.miss,
                    "bypass": r.bypass,
                    "hit_rate": r.hit_rate,
                    "saved_usd": r.saved_usd,
                    "avg_similarity": r.avg_similarity,
                }
                for r in rows
            ]
        )
        c1, c2, c3, c4 = st.columns(4)
        tot = max(1, int(dfc["requests"].sum()))
        hits = int((dfc["hit_exact"] + dfc["hit_semantic"]).sum())
        c1.metric("Combined Hit Rate", f"{hits * 100 / tot:.1f}%")
        c2.metric("Exact Hits", f"{int(dfc['hit_exact'].sum()):,}")
        c3.metric("Semantic Hits", f"{int(dfc['hit_semantic'].sum()):,}")
        c4.metric("Cumulative Saved", f"${dfc['saved_usd'].sum():.6f}")
        st.dataframe(dfc, use_container_width=True)
    ce = _load_json("bench/reports/cache_eval.json")
    if ce:
        st.subheader("Threshold Selection (Hard-Negative Eval)")
        st.json(ce.get("selected", {}))

elif page == "3. Security & Red-Team":
    st.title("Security — PII Redaction & Prompt-Injection Defence")
    rows = store.fetch_agg_guard(limit=2000)
    if rows:
        dfg = pd.DataFrame(
            [
                {
                    "window_start": r.window_start,
                    "tenant_id": r.tenant_id,
                    "flag": r.flag,
                    "flag_count": r.flag_count,
                    "blocked_count": r.blocked_count,
                    "avg_injection_score": r.avg_injection_score,
                }
                for r in rows
            ]
        )
        st.bar_chart(dfg.groupby("flag")["flag_count"].sum())
        st.dataframe(dfg, use_container_width=True)
    rt = _load_json("redteam/baselines/main.json")
    if rt:
        st.subheader("Red-Team CI Gate Baseline")
        st.json(rt)

elif page == "4. Reliability":
    st.title("Reliability — Provider Health, Fallbacks & HPA Autoscaling")
    df = _df_minute()
    if not df.empty:
        st.subheader("Provider Latency & Fallbacks")
        st.dataframe(
            df.groupby("provider").agg(
                requests=("requests", "sum"),
                avg_p50_ms=("latency_p50_ms", "mean"),
                avg_p95_ms=("latency_p95_ms", "mean"),
                fallbacks=("fallback_count", "sum"),
                mean_err=("error_rate", "mean"),
            ),
            use_container_width=True,
        )
    auto = _load_json("bench/reports/autoscaling_experiment.json")
    if auto:
        st.subheader("Kubernetes HPA Comparison (CPU vs In-Flight Requests)")
        st.json(auto.get("summary", {}))
    k6_miss = _load_json("bench/reports/k6_miss_summary.json")
    k6_hit = _load_json("bench/reports/k6_hit60_summary.json")
    if k6_miss or k6_hit:
        st.subheader("Live Native Go k6 Open-Loop Load Summary")
        kc1, kc2 = st.columns(2)
        if k6_miss:
            kc1.caption("CACHE_MODE=miss")
            kc1.json(k6_miss.get("metrics", {}).get("http_req_duration", {}))
        if k6_hit:
            kc2.caption("CACHE_MODE=hit60")
            kc2.json(k6_hit.get("metrics", {}).get("http_req_duration", {}))

elif page == "5. A/B Experiments":
    st.title("A/B Routing Experiments (SRM & Bootstrap CIs)")
    rows = store.fetch_agg_experiment(limit=2000)
    if rows:
        dfe = pd.DataFrame(
            [
                {
                    "day": r.day,
                    "experiment_id": r.experiment_id,
                    "variant": r.variant,
                    "requests": r.requests,
                    "cost_usd": r.cost_usd,
                    "latency_p50_ms": r.latency_p50_ms,
                    "latency_p95_ms": r.latency_p95_ms,
                    "error_rate": r.error_rate,
                }
                for r in rows
            ]
        )
        st.dataframe(dfe, use_container_width=True)
    ab = _load_json("experiments/reports/ab_experiments.json")
    if ab:
        st.subheader("Latest Pre-Registered Experiment Results (X1 / X2 / X3)")
        st.json(ab)
