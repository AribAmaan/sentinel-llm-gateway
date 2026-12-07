"""Cross-check Spark aggregate tables against Gateway Prometheus totals (Section 10.2)."""

from __future__ import annotations

import argparse
import json
from typing import Any

from sentinel.config import get_settings
from sentinel.db.store import ControlPlaneStore


def reconcile_spark_vs_prometheus(
    *,
    store: ControlPlaneStore,
    prom_totals: dict[str, Any],
    cost_tolerance_usd: float = 1e-5,
) -> dict[str, Any]:
    """Compare `agg_minute` totals with gateway Prometheus counter snapshot."""
    rows = store.fetch_agg_minute(limit=100_000)
    sp_req = sum(r.requests for r in rows)
    sp_cost = sum(r.cost_usd for r in rows)
    sp_saved = sum(r.saved_usd for r in rows)
    sp_tin = sum(r.tokens_in for r in rows)
    sp_tout = sum(r.tokens_out for r in rows)
    sp_fb = sum(r.fallback_count for r in rows)

    p_req = int(prom_totals.get("requests", 0))
    p_cost = float(prom_totals.get("cost_usd", 0.0))
    p_saved = float(prom_totals.get("saved_usd", 0.0))
    p_tin = int(prom_totals.get("tokens_in", 0))
    p_tout = int(prom_totals.get("tokens_out", 0))
    p_dropped = int(prom_totals.get("events_dropped", 0))

    req_diff = p_req - sp_req
    cost_diff = abs(p_cost - sp_cost)
    saved_diff = abs(p_saved - sp_saved)
    matched = (
        req_diff == p_dropped
        and cost_diff <= cost_tolerance_usd
        and saved_diff <= cost_tolerance_usd
        and (p_tin == sp_tin or p_dropped > 0)
        and (p_tout == sp_tout or p_dropped > 0)
    )
    return {
        "matched": matched,
        "prometheus": {
            "requests": p_req,
            "cost_usd": round(p_cost, 8),
            "saved_usd": round(p_saved, 8),
            "tokens_in": p_tin,
            "tokens_out": p_tout,
            "events_dropped": p_dropped,
        },
        "spark_agg_minute": {
            "rows": len(rows),
            "requests": sp_req,
            "cost_usd": round(sp_cost, 8),
            "saved_usd": round(sp_saved, 8),
            "tokens_in": sp_tin,
            "tokens_out": sp_tout,
            "fallbacks": sp_fb,
        },
        "deltas": {
            "requests_delta": req_diff,
            "unexplained_loss": req_diff - p_dropped,
            "cost_abs_diff_usd": round(cost_diff, 8),
            "saved_abs_diff_usd": round(saved_diff, 8),
        },
    }


def main() -> None:
    import httpx

    cfg = get_settings()
    parser = argparse.ArgumentParser(description="Reconcile Spark aggregates vs Prometheus counters")
    parser.add_argument("--database-url", default=cfg.database_url)
    parser.add_argument("--gateway-url", default="http://localhost:8080")
    args = parser.parse_args()

    resp = httpx.get(f"{args.gateway_url.rstrip('/')}/api/dashboard/summary", timeout=5.0)
    resp.raise_for_status()
    prom_totals = resp.json()["totals"]
    store = ControlPlaneStore(args.database_url)
    report = reconcile_spark_vs_prometheus(store=store, prom_totals=prom_totals)
    store.close()
    print(json.dumps(report, indent=2))
    if not report["matched"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
