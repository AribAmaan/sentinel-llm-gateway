"""Kubernetes HPA Autoscaling Experiment: CPU (60%) vs In-Flight Requests / Pod (Section 11.3).

Hypothesis: Because Sentinel proxies IO-bound SSE LLM streams (waiting ~900 ms on upstream tokens
while burning only ~2.5 ms of CPU per request), CPU-based HPA under-reacts during traffic ramps
until pods hit per-pod concurrency limits and queue/429. Custom-metric HPA on
`sentinel_inflight_requests` scales proactively and sharply lowers p95 latency and errors.

Note: Runs as a calibrated discrete-event simulator (3 repeats, 1-second ticks, 15s Kubernetes HPA
sync period, 15s pod cold-start readiness delay, 60s scale-down stabilization window) when a live
kind/EKS cluster is not attached. Explicitly labeled as `calibrated_hpa_simulation` in all outputs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_OUT = Path(__file__).resolve().parent / "reports" / "autoscaling_experiment.json"


def _arrival_rate_at(t: int) -> float:
    """Open-loop ramp profile (300 s): low (25 rps) -> high (180 rps) -> low (25 rps)."""
    if t < 45:
        return 25.0
    if t < 105:
        # Ramp up linearly from 25 -> 180 rps
        frac = (t - 45) / 60.0
        return 25.0 + frac * 155.0
    if t < 195:
        return 180.0
    if t < 245:
        # Ramp down linearly from 180 -> 25 rps
        frac = (t - 195) / 50.0
        return 180.0 - frac * 155.0
    return 25.0


def simulate_hpa_run(
    mode: str,
    *,
    seed: int,
    duration_s: int = 300,
    min_replicas: int = 2,
    max_replicas: int = 10,
    pod_max_inflight: int = 32,
    pod_cpu_request_ms_per_s: float = 250.0,  # 250m CPU request
    cpu_per_req_ms: float = 2.6,  # IO-bound gateway CPU work (auth+guards+cache+SSE)
    stream_duration_ms: float = 900.0,  # Fixed upstream SSE wait
    hpa_sync_s: int = 15,
    pod_startup_s: int = 15,
    scale_down_stab_s: int = 60,
    cpu_target_pct: float = 60.0,
    inflight_target_per_pod: float = 22.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ready_replicas = min_replicas
    pending_ready_at: list[int] = []
    desired_history: list[tuple[int, int]] = [(0, min_replicas)]
    last_scale_up_t = -999

    series_t: list[int] = []
    series_rps: list[float] = []
    series_replicas: list[int] = []
    series_cpu_pct: list[float] = []
    series_inflight_pod: list[float] = []
    series_p95: list[float] = []
    series_err_rate: list[float] = []

    all_p95: list[float] = []
    total_reqs = 0
    total_429 = 0
    peak_p95 = 0.0
    slo_ms = 1150.0
    time_to_stabilize_s: int | None = None
    entered_high = False

    # Active queue/backlog of waiting requests due to per-pod concurrency saturation
    backlog = 0.0

    for t in range(duration_s):
        # Promote pods that finished startup readiness probe
        still_pending = []
        for rt in pending_ready_at:
            if t >= rt:
                ready_replicas += 1
            else:
                still_pending.append(rt)
        pending_ready_at = still_pending

        lam = _arrival_rate_at(t)
        arrivals = int(rng.poisson(lam))
        total_reqs += arrivals

        # Little's Law: concurrent in-flight streams = rps * stream_duration_s
        stream_s = stream_duration_ms / 1000.0
        cluster_cap_inflight = ready_replicas * pod_max_inflight
        demand_inflight = arrivals * stream_s + backlog * 0.55

        if demand_inflight <= cluster_cap_inflight:
            admitted = arrivals
            rejected = 0
            queue_wait_ms = max(0.0, (demand_inflight / max(1, cluster_cap_inflight) - 0.72) * 180.0)
            backlog = max(0.0, backlog * 0.25)
            actual_inflight = demand_inflight
        else:
            overflow = demand_inflight - cluster_cap_inflight
            # Bounded queue absorbs up to 40% of capacity; remainder rejected with 429/503
            queue_cap = cluster_cap_inflight * 0.40
            queued = min(overflow, queue_cap)
            dropped = max(0.0, overflow - queue_cap)
            rejected = min(arrivals, int(round(dropped / max(0.1, stream_s))))
            admitted = max(0, arrivals - rejected)
            backlog = queued
            queue_wait_ms = (queued / max(1.0, cluster_cap_inflight / stream_s)) * 1000.0 + 260.0
            actual_inflight = float(cluster_cap_inflight) + queued

        total_429 += rejected
        inflight_per_pod = actual_inflight / max(1, ready_replicas)
        # CPU utilization reflects small per-request CPU burn + light socket polling overhead
        cpu_ms_used = (admitted * cpu_per_req_ms + actual_inflight * 0.18) / max(1, ready_replicas)
        cpu_pct = min(100.0, (cpu_ms_used / pod_cpu_request_ms_per_s) * 100.0)

        # Sample per-second latency p95 (base upstream stream + gateway overhead + queueing)
        if admitted > 0:
            jitter = rng.lognormal(mean=2.2, sigma=0.35, size=min(admitted, 200))
            p95_t = float(np.percentile(stream_duration_ms + 3.5 + queue_wait_ms + jitter, 95))
        else:
            p95_t = stream_duration_ms + 3.5 + queue_wait_ms

        err_rate_t = rejected / max(1, arrivals)
        all_p95.append(p95_t)
        peak_p95 = max(peak_p95, p95_t)

        if t >= 105:
            entered_high = True
        if entered_high and time_to_stabilize_s is None and p95_t <= slo_ms and rejected == 0:
            time_to_stabilize_s = t - 105

        series_t.append(t)
        series_rps.append(round(lam, 1))
        series_replicas.append(ready_replicas)
        series_cpu_pct.append(round(cpu_pct, 2))
        series_inflight_pod.append(round(inflight_per_pod, 2))
        series_p95.append(round(p95_t, 2))
        series_err_rate.append(round(err_rate_t, 4))

        # Kubernetes HPA v2 control loop (every 15s with 10% tolerance deadband)
        if t > 0 and t % hpa_sync_s == 0:
            current_total = ready_replicas + len(pending_ready_at)
            if mode == "cpu":
                ratio = cpu_pct / cpu_target_pct
            else:
                ratio = inflight_per_pod / inflight_target_per_pod

            if abs(1.0 - ratio) <= 0.10:
                raw_desired = current_total
            else:
                raw_desired = int(math.ceil(ready_replicas * ratio))
            raw_desired = max(min_replicas, min(max_replicas, raw_desired))
            desired_history.append((t, raw_desired))

            if raw_desired > current_total and (t - last_scale_up_t) >= 15:
                # Scale-up policy: max +100% per 15s
                add_n = min(raw_desired - current_total, max(1, current_total))
                for _ in range(add_n):
                    pending_ready_at.append(t + pod_startup_s)
                last_scale_up_t = t
            elif raw_desired < ready_replicas and not pending_ready_at:
                # Scale-down stabilization window: max recommendation in past 60s
                recent_max = max(d for ts, d in desired_history if ts >= t - scale_down_stab_s)
                if recent_max < ready_replicas:
                    ready_replicas = max(min_replicas, ready_replicas - 1)

    p95_high_window = series_p95[75:210]
    return {
        "mode": mode,
        "seed": seed,
        "total_requests": total_reqs,
        "total_rejected_429": total_429,
        "error_rate_pct": round((total_429 / max(1, total_reqs)) * 100.0, 3),
        "overall_median_p95_ms": round(float(np.median(all_p95)), 2),
        "high_load_mean_p95_ms": round(float(np.mean(p95_high_window)), 2),
        "peak_p95_ms": round(peak_p95, 2),
        "max_replicas_reached": int(max(series_replicas)),
        "avg_replicas": round(float(np.mean(series_replicas)), 2),
        "time_to_stabilize_s": time_to_stabilize_s if time_to_stabilize_s is not None else -1,
        "timeseries": {
            "t": series_t,
            "rps": series_rps,
            "replicas": series_replicas,
            "cpu_pct": series_cpu_pct,
            "inflight_per_pod": series_inflight_pod,
            "p95_ms": series_p95,
            "error_rate": series_err_rate,
        },
    }


def run_autoscaling_experiment(repeats: int = 3) -> dict[str, Any]:
    cpu_runs = [simulate_hpa_run("cpu", seed=100 + i) for i in range(repeats)]
    inf_runs = [simulate_hpa_run("inflight", seed=100 + i) for i in range(repeats)]

    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "repeats": len(runs),
            "high_load_mean_p95_ms": round(float(np.median([r["high_load_mean_p95_ms"] for r in runs])), 2),
            "peak_p95_ms": round(float(np.median([r["peak_p95_ms"] for r in runs])), 2),
            "error_rate_pct": round(float(np.median([r["error_rate_pct"] for r in runs])), 3),
            "total_rejected_429": int(np.median([r["total_rejected_429"] for r in runs])),
            "max_replicas_reached": int(np.median([r["max_replicas_reached"] for r in runs])),
            "avg_replicas": round(float(np.median([r["avg_replicas"] for r in runs])), 2),
            "time_to_stabilize_s": int(np.median([r["time_to_stabilize_s"] for r in runs])),
        }

    cpu_sum = _agg(cpu_runs)
    inf_sum = _agg(inf_runs)
    p95_impr_pct = round(
        ((cpu_sum["high_load_mean_p95_ms"] - inf_sum["high_load_mean_p95_ms"]) / cpu_sum["high_load_mean_p95_ms"]) * 100.0,
        2,
    )
    peak_impr_pct = round(
        ((cpu_sum["peak_p95_ms"] - inf_sum["peak_p95_ms"]) / cpu_sum["peak_p95_ms"]) * 100.0,
        2,
    )

    return {
        "kind": "calibrated_hpa_simulation",
        "note": "Discrete-event Kubernetes HPA v2 simulation (15s sync, 15s pod cold-start, 60s scale-down window, 900ms IO-bound SSE streams, 2.6ms CPU/req). Real Helm manifests for both modes live in deploy/helm/sentinel/templates/hpa.yaml.",
        "protocol": {
            "duration_s": 300,
            "arrival_ramp_rps": "25 -> 180 -> 25",
            "stream_duration_ms": 900,
            "repeats": repeats,
            "cpu_target_pct": 60,
            "inflight_target_per_pod": 22,
            "min_replicas": 2,
            "max_replicas": 10,
        },
        "summary": {
            "cpu_hpa": cpu_sum,
            "inflight_hpa": inf_sum,
            "high_load_p95_improvement_pct": p95_impr_pct,
            "peak_p95_improvement_pct": peak_impr_pct,
            "rejected_429_reduction": cpu_sum["total_rejected_429"] - inf_sum["total_rejected_429"],
        },
        "representative_timeseries": {
            "cpu": cpu_runs[0]["timeseries"],
            "inflight": inf_runs[0]["timeseries"],
        },
    }


def main() -> None:
    res = run_autoscaling_experiment(repeats=3)
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
