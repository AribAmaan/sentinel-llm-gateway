"""Reproducible open-loop asyncio benchmark harness for Scenarios S0–S10 (Section 13).

Uses open-loop constant-arrival-rate scheduling (avoids coordinated omission), separate warm-up
and measurement phases, multiple repeats (default 5) with median & IQR reporting, per-stage
overhead spans, full environment disclosure, and live subprocess uvicorn servers on localhost.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil

from sentinel.auth.policy import get_policy_preset
from sentinel.schemas import (
    CachePolicy,
    GuardrailPolicy,
    LimitsPolicy,
    RouteTarget,
    RoutingPolicy,
    TenantPolicy,
)

DEFAULT_OUT = Path(__file__).resolve().parent / "reports" / "benchmark_results.json"
DEFAULT_MD = Path(__file__).resolve().parent / "reports" / "benchmark_report.md"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout_s: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.15)
    raise RuntimeError(f"Service at {url} did not become ready within {timeout_s}s")


def _iqr(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "median": round(float(q50), 3),
        "p25": round(float(q25), 3),
        "p75": round(float(q75), 3),
        "iqr": round(float(q75 - q25), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def _start_mock(port: int, *, latency_ms: float = 15.0, ttft_ms: float = 8.0, tps: float = 200.0) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "sentinel.providers.mock",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--latency-ms",
        str(latency_ms),
        "--ttft-ms",
        str(ttft_ms),
        "--tokens-per-sec",
        str(tps),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_ready(f"http://127.0.0.1:{port}/healthz")
    return proc


def _start_gateway(
    port: int,
    *,
    mock_url: str,
    db_path: Path,
    spool_path: Path,
    admin_key: str = "bench-admin-key",
    max_inflight: int = 1200,
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env.update(
        {
            "SENTINEL_ENV": "test",
            "SENTINEL_HOST": "127.0.0.1",
            "SENTINEL_PORT": str(port),
            "SENTINEL_LOG_LEVEL": "ERROR",
            "SENTINEL_ADMIN_API_KEY": admin_key,
            "SENTINEL_BOOTSTRAP_DEMO": "false",
            "SENTINEL_DATABASE_URL": f"sqlite:///{db_path}",
            "SENTINEL_REDIS_URL": "",
            "SENTINEL_KAFKA_ENABLED": "false",
            "SENTINEL_EVENT_SPOOL_ENABLED": "true",
            "SENTINEL_EVENT_SPOOL_PATH": str(spool_path),
            "SENTINEL_MOCK_ENABLED": "true",
            "SENTINEL_MOCK_BASE_URL": mock_url,
            "SENTINEL_GLOBAL_MAX_INFLIGHT": str(max_inflight),
            "SENTINEL_CACHE_EMBED_BACKEND": "local",
        }
    )
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "sentinel.api.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "error",
        "--no-access-log",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_ready(f"http://127.0.0.1:{port}/readyz")
    return proc


def _tree_rss_mb(pid: int) -> float:
    """Measure RSS including child Python worker behind Windows venv launcher stub."""
    total = 0
    with contextlib.suppress(Exception):
        p = psutil.Process(pid)
        total += p.memory_info().rss
        for ch in p.children(recursive=True):
            with contextlib.suppress(Exception):
                total += ch.memory_info().rss
    return total / (1024.0 * 1024.0)


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    children: list[psutil.Process] = []
    with contextlib.suppress(Exception):
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for ch in children:
            with contextlib.suppress(Exception):
                ch.terminate()
    proc.terminate()
    try:
        proc.wait(timeout=4.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)
    for ch in children:
        with contextlib.suppress(Exception):
            ch.wait(timeout=2.0)
            if ch.is_running():
                ch.kill()


def _provision_tenant(gw_url: str, admin_key: str, name: str, policy: TenantPolicy) -> tuple[str, str]:
    r1 = httpx.post(
        f"{gw_url}/admin/tenants",
        headers={"X-Admin-Key": admin_key},
        json={"name": name, "policy": policy.model_dump(mode="json"), "monthly_budget_usd": 1_000_000.0},
        timeout=5.0,
    )
    r1.raise_for_status()
    tid = r1.json()["id"]
    r2 = httpx.post(
        f"{gw_url}/admin/keys",
        headers={"X-Admin-Key": admin_key},
        json={"tenant_id": tid},
        timeout=5.0,
    )
    r2.raise_for_status()
    return tid, r2.json()["api_key"]


async def _open_loop_run(
    urls: list[str],
    *,
    api_key: str | None,
    arrival_rps: float,
    duration_s: float,
    warmup_s: float = 0.8,
    prompts: list[str] | None = None,
    hit_ratio: float = 0.0,
    bypass_cache: bool = True,
    gw_pids: list[int] | None = None,
) -> dict[str, Any]:
    """True open-loop constant-arrival-rate executor (dispatches at fixed 1/rate intervals)."""
    hot = prompts or [
        "How do I request a refund of 500 rupees for a failed order?",
        "How do I reset my forgotten account password?",
        "Explain the difference between CGST and IGST taxes in India.",
        "What documents are required for GST merchant KYC verification?",
        "How do I track my parcel delivery status?",
    ]
    headers_base: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers_base["Authorization"] = f"Bearer {api_key}"
    if bypass_cache:
        headers_base["Cache-Control"] = "no-cache"

    limits = httpx.Limits(max_connections=300, max_keepalive_connections=120)
    async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
        # Seed hot prompts when measuring cache hit ratio > 0
        if hit_ratio > 0 and not bypass_cache:
            for hp in hot:
                await client.post(
                    f"{urls[0]}/v1/chat/completions",
                    headers=headers_base,
                    json={
                        "model": "fast",
                        "temperature": 0.0,
                        "max_tokens": 48,
                        "messages": [{"role": "user", "content": hp}],
                    },
                )

        # Warm-up phase (excluded from measurements)
        warm_n = max(4, int(arrival_rps * warmup_s))
        warm_tasks = []
        for i in range(warm_n):
            u = urls[i % len(urls)]
            p = hot[i % len(hot)] if (hit_ratio > 0 and not bypass_cache) else f"Warmup question #{i}"
            warm_tasks.append(
                asyncio.create_task(
                    client.post(
                        f"{u}/v1/chat/completions",
                        headers=headers_base,
                        json={
                            "model": "fast",
                            "temperature": 0.0,
                            "max_tokens": 48,
                            "messages": [{"role": "user", "content": p}],
                        },
                    )
                )
            )
            await asyncio.sleep(1.0 / max(1.0, arrival_rps))
        await asyncio.gather(*warm_tasks, return_exceptions=True)

        # Snapshot RSS before
        procs = [psutil.Process(pid) for pid in (gw_pids or [])]
        for pr in procs:
            with contextlib.suppress(Exception):
                pr.cpu_percent(interval=None)

        # Measurement window
        total_n = max(10, int(round(arrival_rps * duration_s)))
        interval = 1.0 / max(1.0, arrival_rps)
        latencies: list[float] = []
        overheads: list[float] = []
        stages_acc: dict[str, list[float]] = defaultdict(list)
        ok_count = 0
        err_count = 0
        rl_count = 0
        cache_hits = 0

        run_nonce = int(time.perf_counter_ns() % 10_000_000)

        async def _fire(idx: int) -> None:
            nonlocal ok_count, err_count, rl_count, cache_hits
            u = urls[idx % len(urls)]
            use_hot = hit_ratio > 0 and ((idx % 10) < int(round(hit_ratio * 10)))
            prompt = (
                hot[idx % len(hot)]
                if use_hot
                else f"Explain Indian GST rule {run_nonce}-{idx * 17 + 3} for invoice compliance checking."
            )
            t0 = time.perf_counter()
            try:
                resp = await client.post(
                    f"{u}/v1/chat/completions",
                    headers=headers_base,
                    json={
                        "model": "fast",
                        "temperature": 0.0,
                        "max_tokens": 48,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                dt = (time.perf_counter() - t0) * 1000.0
                latencies.append(dt)
                if resp.status_code == 200:
                    ok_count += 1
                    if resp.headers.get("x-sentinel-cache") == "hit":
                        cache_hits += 1
                    ov = resp.headers.get("x-sentinel-overhead-ms")
                    if ov:
                        overheads.append(float(ov))
                    st_raw = resp.headers.get("x-sentinel-stages")
                    if st_raw:
                        for sk, sv in json.loads(st_raw).items():
                            stages_acc[sk].append(float(sv))
                elif resp.status_code == 429:
                    rl_count += 1
                    err_count += 1
                else:
                    err_count += 1
            except Exception:
                latencies.append((time.perf_counter() - t0) * 1000.0)
                err_count += 1

        t_start = time.perf_counter()
        tasks: list[asyncio.Task[None]] = []
        for i in range(total_n):
            target_t = t_start + i * interval
            sleep_for = target_t - time.perf_counter()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
            tasks.append(asyncio.create_task(_fire(i)))
        await asyncio.gather(*tasks, return_exceptions=True)
        wall_s = max(0.001, time.perf_counter() - t_start)

        rss_mb = sum(_tree_rss_mb(pid) for pid in (gw_pids or []))

    arr = np.asarray(latencies or [0.0], dtype=np.float64)
    ov_arr = np.asarray(overheads, dtype=np.float64) if overheads else None
    stage_medians = {k: round(float(np.median(v)), 4) for k, v in sorted(stages_acc.items())}
    return {
        "total_requests": total_n,
        "ok": ok_count,
        "errors": err_count,
        "rate_limited": rl_count,
        "error_rate": round(err_count / max(1, total_n), 5),
        "achieved_rps": round(ok_count / wall_s, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "overhead_p50_ms": round(float(np.percentile(ov_arr, 50)), 3) if ov_arr is not None else 0.0,
        "overhead_p95_ms": round(float(np.percentile(ov_arr, 95)), 3) if ov_arr is not None else 0.0,
        "cache_hit_rate": round(cache_hits / max(1, ok_count), 4),
        "rss_mb": round(rss_mb, 2),
        "stage_medians_ms": stage_medians,
    }


async def _run_repeated(
    label: str,
    repeats: int,
    coro_factory: Any,
) -> dict[str, Any]:
    runs = []
    for _ in range(repeats):
        runs.append(await coro_factory())
    stage_keys: set[str] = set()
    for r in runs:
        stage_keys.update(r.get("stage_medians_ms", {}).keys())
    stage_med = {
        k: round(float(np.median([r["stage_medians_ms"].get(k, 0.0) for r in runs])), 4)
        for k in sorted(stage_keys)
    }
    p50_s = _iqr([r["p50_ms"] for r in runs])
    p95_s = _iqr([r["p95_ms"] for r in runs])
    p99_s = _iqr([r["p99_ms"] for r in runs])
    ov50_s = _iqr([r["overhead_p50_ms"] for r in runs])
    ov95_s = _iqr([r["overhead_p95_ms"] for r in runs])
    rps_s = _iqr([r["achieved_rps"] for r in runs])
    return {
        "label": label,
        "repeats": repeats,
        "requests_per_run": runs[0]["total_requests"],
        "rps": rps_s["median"],
        "rps_iqr": rps_s["iqr"],
        "p50_ms": p50_s["median"],
        "p50_iqr_ms": p50_s["iqr"],
        "p95_ms": p95_s["median"],
        "p95_iqr_ms": p95_s["iqr"],
        "p99_ms": p99_s["median"],
        "overhead_p50_ms": ov50_s["median"],
        "overhead_p95_ms": ov95_s["median"],
        "overhead_p95_iqr_ms": ov95_s["iqr"],
        "error_rate": round(float(np.median([r["error_rate"] for r in runs])), 5),
        "cache_hit_rate": round(float(np.median([r["cache_hit_rate"] for r in runs])), 4),
        "rss_mb": round(float(np.median([r["rss_mb"] for r in runs])), 2),
        "stage_medians_ms": stage_med,
    }


async def _run_s7_concurrent_streams(
    gw_url: str,
    api_key: str,
    *,
    concurrency: int,
    gw_pid: int,
) -> dict[str, Any]:
    """S7: High-concurrency SSE streaming test measuring TTFT, chunk gaps, and RSS memory."""
    rss_before = _tree_rss_mb(gw_pid)
    ttfts: list[float] = []
    totals: list[float] = []
    ok = 0
    errs = 0

    limits = httpx.Limits(max_connections=concurrency + 32, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=30.0) as client:
        async def _one(i: int) -> None:
            nonlocal ok, errs
            t0 = time.perf_counter()
            got_first = False
            try:
                async with client.stream(
                    "POST",
                    f"{gw_url}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Cache-Control": "no-cache"},
                    json={
                        "model": "fast",
                        "stream": True,
                        "temperature": 0.0,
                        "messages": [{"role": "user", "content": f"Stream compliance note #{i}"}],
                    },
                ) as resp:
                    if resp.status_code != 200:
                        errs += 1
                        return
                    async for line in resp.aiter_lines():
                        if line.startswith("data: ") and not got_first:
                            ttfts.append((time.perf_counter() - t0) * 1000.0)
                            got_first = True
                        if line == "data: [DONE]":
                            break
                    totals.append((time.perf_counter() - t0) * 1000.0)
                    ok += 1
            except Exception:
                errs += 1

        t_wall = time.perf_counter()
        await asyncio.gather(*(_one(i) for i in range(concurrency)))
        wall_s = time.perf_counter() - t_wall

    rss_after = _tree_rss_mb(gw_pid)
    t_arr = np.asarray(ttfts or [0.0], dtype=np.float64)
    tot_arr = np.asarray(totals or [0.0], dtype=np.float64)
    return {
        "label": f"{concurrency} concurrent SSE streams",
        "concurrency": concurrency,
        "ok": ok,
        "errors": errs,
        "error_rate": round(errs / max(1, concurrency), 5),
        "wall_s": round(wall_s, 3),
        "rps": round(ok / max(0.001, wall_s), 2),
        "ttft_p50_ms": round(float(np.percentile(t_arr, 50)), 2),
        "ttft_p95_ms": round(float(np.percentile(t_arr, 95)), 2),
        "p50_ms": round(float(np.percentile(tot_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(tot_arr, 95)), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
    }


async def _run_s8_failover(
    gw_url: str,
    mock_url: str,
    api_key: str,
) -> dict[str, Any]:
    """S8: Inject full outage on primary HTTP mock -> verify circuit breaker + fallback."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        # Phase 1: healthy primary
        r_ok = await client.post(
            f"{gw_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Cache-Control": "no-cache"},
            json={"model": "fast", "messages": [{"role": "user", "content": "pre-outage ping"}]},
        )
        assert r_ok.status_code == 200
        pre_prov = r_ok.headers.get("x-sentinel-provider")

        # Phase 2: inject 100% outage on primary mock
        await client.post(f"{mock_url}/_mock/config", json={"outage": True})
        t_outage = time.perf_counter()
        ok_after = 0
        failed_after = 0
        fallback_hits = 0
        first_fallback_ms: float | None = None
        lats: list[float] = []
        for i in range(15):
            t0 = time.perf_counter()
            r = await client.post(
                f"{gw_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Cache-Control": "no-cache"},
                json={"model": "fast", "messages": [{"role": "user", "content": f"outage req {i}"}]},
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            if r.status_code == 200:
                ok_after += 1
                if r.headers.get("x-sentinel-provider") == "mock-fallback":
                    fallback_hits += 1
                    if first_fallback_ms is None:
                        first_fallback_ms = (time.perf_counter() - t_outage) * 1000.0
            else:
                failed_after += 1

        summary = (await client.get(f"{gw_url}/api/dashboard/summary")).json()
        primary_cb = next(
            (b for b in summary["breakers"] if b["provider"] == "mock-primary"), {}
        )
        # Restore mock health
        await client.post(f"{mock_url}/_mock/config", json={"outage": False})

    arr = np.asarray(lats, dtype=np.float64)
    return {
        "label": "Primary provider full outage -> fallback + circuit breaker",
        "pre_outage_provider": pre_prov,
        "requests_during_outage": 15,
        "succeeded_via_fallback": ok_after,
        "failed_requests": failed_after,
        "error_rate": round(failed_after / 15.0, 5),
        "fallback_responses": fallback_hits,
        "failover_time_ms": round(first_fallback_ms or 0.0, 2),
        "primary_breaker_state": primary_cb.get("state", "unknown"),
        "primary_breaker_trips": primary_cb.get("trips_total", 0),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


async def _run_s9_disconnect_cancel(
    gw_url: str,
    mock_url: str,
    api_key: str,
    *,
    trials: int = 12,
) -> dict[str, Any]:
    """S9: Client disconnects mid-stream -> verify upstream mock cancels stream (saves tokens/$)."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        # Slow down token emission so mid-stream cancel definitely happens mid-generation
        await client.post(
            f"{mock_url}/_mock/config",
            json={"ttft_ms": 5.0, "tokens_per_sec": 12.0, "outage": False},
        )
        await client.post(f"{mock_url}/_mock/reset")
        for i in range(trials):
            async with client.stream(
                "POST",
                f"{gw_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Cache-Control": "no-cache"},
                json={
                    "model": "fast",
                    "stream": True,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Write a detailed multi-part response about GST filing step {i} and ITC reconciliation.",
                        }
                    ],
                },
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        # Abort immediately after first token chunk!
                        break
        await asyncio.sleep(0.35)
        mock_stats = (await client.get(f"{mock_url}/_mock/stats")).json()
        # Restore fast mock speed
        await client.post(
            f"{mock_url}/_mock/config",
            json={"ttft_ms": 8.0, "tokens_per_sec": 200.0},
        )
    cancelled = int(mock_stats.get("cancelled_streams", 0))
    return {
        "label": "Client disconnect mid-stream -> upstream cancellation",
        "trials": trials,
        "mock_total_streams": int(mock_stats.get("total_requests", 0)),
        "mock_completed_streams": int(mock_stats.get("completed_requests", 0)),
        "mock_cancelled_streams": cancelled,
        "cancel_propagation_rate": round(cancelled / max(1, trials), 4),
    }


def _policy_for(name: str) -> TenantPolicy:
    base_limits = LimitsPolicy(
        rpm=1_000_000,
        tpm=1_000_000_000,
        key_rpm=1_000_000,
        key_tpm=1_000_000_000,
        max_concurrency=2048,
        monthly_budget_usd=1_000_000.0,
    )
    routing = RoutingPolicy(
        strategy="static_priority",
        fallback_enabled=True,
        max_retries=0,
        aliases={
            "fast": [
                RouteTarget(provider="mock-primary", model="mock-fast", priority=1, weight=1.0),
                RouteTarget(provider="mock-fallback", model="mock-fast", priority=2, weight=1.0),
            ]
        },
    )
    if name == "S1":
        p = get_policy_preset("passthrough")
        p.routing = routing
        return p
    if name == "S2":
        p = get_policy_preset("passthrough")
        p.limits = base_limits
        p.limits.daily_budget_usd = 500_000.0
        p.routing = routing
        return p
    if name == "S3":
        return TenantPolicy(
            guardrails=GuardrailPolicy(
                pii_mode="mask",
                pii_reversible=True,
                injection_l1_enabled=True,
                injection_l2_enabled=False,
                injection_action="block",
                canary_enabled=False,
                output_guard_action="off",
            ),
            cache=CachePolicy(enabled=False, semantic_enabled=False),
            limits=base_limits,
            routing=routing,
            events_enabled=False,
        )
    if name == "S4":
        return TenantPolicy(
            guardrails=GuardrailPolicy(
                pii_mode="mask",
                pii_reversible=True,
                injection_l1_enabled=True,
                injection_l2_enabled=True,
                injection_action="block",
                canary_enabled=True,
                output_guard_action="block",
            ),
            cache=CachePolicy(enabled=False, semantic_enabled=False),
            limits=base_limits,
            routing=routing,
            events_enabled=False,
        )
    if name == "S5":
        return TenantPolicy(
            guardrails=GuardrailPolicy(
                pii_mode="mask",
                pii_reversible=True,
                injection_l1_enabled=True,
                injection_l2_enabled=True,
                injection_action="block",
                canary_enabled=True,
                output_guard_action="block",
            ),
            cache=CachePolicy(enabled=True, semantic_enabled=True, similarity_threshold=0.72),
            limits=base_limits,
            routing=routing,
            events_enabled=False,
        )
    # S6: full stack + async events enabled
    return TenantPolicy(
        guardrails=GuardrailPolicy(
            pii_mode="mask",
            pii_reversible=True,
            injection_l1_enabled=True,
            injection_l2_enabled=True,
            injection_action="block",
            canary_enabled=True,
            output_guard_action="block",
        ),
        cache=CachePolicy(enabled=True, semantic_enabled=True, similarity_threshold=0.72),
        limits=base_limits,
        routing=routing,
        events_enabled=True,
    )


async def run_all_benchmarks(
    *,
    repeats: int = 5,
    rate: float = 40.0,
    duration_s: float = 2.5,
    mock_latency_ms: float = 15.0,
    s7_streams: int = 200,
    smoke: bool = False,
) -> dict[str, Any]:
    if smoke:
        repeats = min(repeats, 2)
        duration_s = 1.5
        s7_streams = 50

    admin_key = "bench-admin-key"
    mock_port = _free_port()
    gw_port = _free_port()
    mock_url = f"http://127.0.0.1:{mock_port}"
    gw_url = f"http://127.0.0.1:{gw_port}"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_p = Path(tmp)
        mock_proc = _start_mock(mock_port, latency_ms=mock_latency_ms, ttft_ms=8.0, tps=200.0)
        gw_proc = _start_gateway(
            gw_port,
            mock_url=mock_url,
            db_path=tmp_p / "bench.db",
            spool_path=tmp_p / "events.jsonl",
            admin_key=admin_key,
        )
        extra_procs: list[subprocess.Popen[bytes]] = []
        try:
            keys: dict[str, str] = {}
            for sname in ("S1", "S2", "S3", "S4", "S5", "S6"):
                _, keys[sname] = _provision_tenant(gw_url, admin_key, f"bench-{sname}", _policy_for(sname))

            scenarios: dict[str, Any] = {}
            print(f"Running S0 (direct mock, {repeats} repeats @ {rate} rps)...")
            scenarios["S0"] = await _run_repeated(
                "Direct client -> mock provider (reference)",
                repeats,
                lambda: _open_loop_run([mock_url], api_key=None, arrival_rps=rate, duration_s=duration_s, bypass_cache=True),
            )
            print("Running S1 (gateway passthrough, auth only)...")
            scenarios["S1"] = await _run_repeated(
                "Gateway passthrough (auth only)",
                repeats,
                lambda: _open_loop_run([gw_url], api_key=keys["S1"], arrival_rps=rate, duration_s=duration_s, bypass_cache=True, gw_pids=[gw_proc.pid]),
            )
            print("Running S2 (+ rate limit + daily/monthly budget)...")
            scenarios["S2"] = await _run_repeated(
                "+ Rate limit (RPM/TPM) + budget reservation",
                repeats,
                lambda: _open_loop_run([gw_url], api_key=keys["S2"], arrival_rps=rate, duration_s=duration_s, bypass_cache=True, gw_pids=[gw_proc.pid]),
            )
            print("Running S3 (+ PII regex + L1 injection heuristics)...")
            scenarios["S3"] = await _run_repeated(
                "+ Indian PII redaction + L1 injection heuristics",
                repeats,
                lambda: _open_loop_run([gw_url], api_key=keys["S3"], arrival_rps=rate, duration_s=duration_s, bypass_cache=True, gw_pids=[gw_proc.pid]),
            )
            print("Running S4 (+ L2 injection classifier + canary + output guard)...")
            scenarios["S4"] = await _run_repeated(
                "+ L2 ML injection classifier + L3 canary + output guard",
                repeats,
                lambda: _open_loop_run([gw_url], api_key=keys["S4"], arrival_rps=rate, duration_s=duration_s, bypass_cache=True, gw_pids=[gw_proc.pid]),
            )
            for hr, tag in ((0.0, "S5_0"), (0.30, "S5_30"), (0.60, "S5_60")):
                print(f"Running {tag} (+ guarded semantic cache @ {int(hr*100)}% hit workload)...")
                httpx.post(f"{gw_url}/admin/cache/purge", headers={"X-Admin-Key": admin_key}, timeout=5.0)
                scenarios[tag] = await _run_repeated(
                    f"+ Guarded semantic cache ({int(hr*100)}% hit workload)",
                    repeats,
                    lambda hr_val=hr: _open_loop_run(
                        [gw_url],
                        api_key=keys["S5"],
                        arrival_rps=rate,
                        duration_s=duration_s,
                        hit_ratio=hr_val,
                        bypass_cache=False,
                        gw_pids=[gw_proc.pid],
                    ),
                )
            print("Running S6 (+ async telemetry event pipeline on)...")
            scenarios["S6"] = await _run_repeated(
                "+ Async Kafka/spool event pipeline (full stack, 0% hit)",
                repeats,
                lambda: _open_loop_run([gw_url], api_key=keys["S6"], arrival_rps=rate, duration_s=duration_s, bypass_cache=True, gw_pids=[gw_proc.pid]),
            )

            print(f"Running S7 ({s7_streams} concurrent SSE streams)...")
            scenarios["S7"] = await _run_s7_concurrent_streams(
                gw_url, keys["S1"], concurrency=s7_streams, gw_pid=gw_proc.pid
            )

            # Run S9 before S8 so mock-primary circuit breaker is healthy/closed
            print("Running S9 (client disconnect mid-stream -> upstream cancel)...")
            scenarios["S9"] = await _run_s9_disconnect_cancel(gw_url, mock_url, keys["S1"])

            # S10: 1 / 2 / 4 multi-process replicas scale-out benchmark (CPU+IO L2 full stack)
            scale_out: dict[str, Any] = {}
            if not smoke:
                print("Running S10 (1 / 2 / 4 uvicorn replicas scale-out)...")
                shared_db = tmp_p / "bench.db"
                extra_urls: list[str] = [gw_url]
                extra_pids: list[int] = [gw_proc.pid]
                for idx in range(3):
                    ep = _free_port()
                    ep_proc = _start_gateway(
                        ep,
                        mock_url=mock_url,
                        db_path=shared_db,
                        spool_path=tmp_p / f"events_{idx+2}.jsonl",
                        admin_key=admin_key,
                    )
                    extra_procs.append(ep_proc)
                    extra_urls.append(f"http://127.0.0.1:{ep}")
                    extra_pids.append(ep_proc.pid)

                for rep_cnt, target_rps in ((1, 45.0), (2, 85.0), (4, 140.0)):
                    r_urls = extra_urls[:rep_cnt]
                    r_pids = extra_pids[:rep_cnt]
                    res = await _run_repeated(
                        f"S10 {rep_cnt} replica(s) @ {int(target_rps)} target rps",
                        3,
                        lambda u=r_urls, p=r_pids, tr=target_rps: _open_loop_run(
                            u,
                            api_key=keys["S4"],
                            arrival_rps=tr,
                            duration_s=2.0,
                            bypass_cache=True,
                            gw_pids=p,
                        ),
                    )
                    res["replicas"] = rep_cnt
                    res["target_rps"] = target_rps
                    scale_out[str(rep_cnt)] = res
                scenarios["S10"] = {
                    "label": "Multi-replica scale-out (1 / 2 / 4 uvicorn processes)",
                    "replicas": scale_out,
                    "rps": scale_out["4"]["rps"],
                    "p50_ms": scale_out["4"]["p50_ms"],
                    "p95_ms": scale_out["4"]["p95_ms"],
                    "overhead_p95_ms": scale_out["4"]["overhead_p95_ms"],
                    "error_rate": scale_out["4"]["error_rate"],
                }

            # Run S8 outage failover last (intentionally opens mock-primary circuit breaker)
            print("Running S8 (provider outage -> circuit breaker + fallback)...")
            scenarios["S8"] = await _run_s8_failover(gw_url, mock_url, keys["S4"])

            # Compute added latency deltas vs S0 reference
            s0_p50 = scenarios["S0"]["p50_ms"]
            s0_p95 = scenarios["S0"]["p95_ms"]
            for sid in ("S1", "S2", "S3", "S4", "S5_0", "S5_30", "S5_60", "S6"):
                scenarios[sid]["delta_vs_s0_p50_ms"] = round(scenarios[sid]["p50_ms"] - s0_p50, 3)
                scenarios[sid]["delta_vs_s0_p95_ms"] = round(scenarios[sid]["p95_ms"] - s0_p95, 3)

            env_info = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "os": platform.platform(),
                "machine": platform.machine(),
                "cpu_logical_cores": os.cpu_count(),
                "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
                "python_version": platform.python_version(),
                "mock_latency_ms": mock_latency_ms,
                "target_arrival_rps": rate,
                "measurement_window_s": duration_s,
                "repeats": repeats,
                "executor": "open-loop constant-arrival-rate (asyncio + httpx)",
                "limitation": "Measured on a single host machine with deterministic mock provider; load generator shares localhost CPU with gateway.",
            }
            return {"environment": env_info, "scenarios": scenarios}
        finally:
            for ep in extra_procs:
                _stop_proc(ep)
            _stop_proc(gw_proc)
            _stop_proc(mock_proc)


def write_markdown_report(data: dict[str, Any], path: Path) -> None:
    env = data["environment"]
    sc = data["scenarios"]
    lines = [
        "# Sentinel Benchmark Report (Open-Loop S0–S10)",
        "",
        f"- **Timestamp (UTC):** `{env['timestamp_utc']}`",
        f"- **Host:** `{env['os']}` · `{env['cpu_logical_cores']}` logical cores · `{env['ram_total_gb']} GB` RAM · Python `{env['python_version']}`",
        f"- **Method:** Open-loop `constant-arrival-rate` (`{env['target_arrival_rps']} req/s`), fixed mock latency `{env['mock_latency_ms']} ms`, separate warm-up, `{env['repeats']}` repeats (median & IQR reported).",
        f"- **Honest Limitation:** {env['limitation']}",
        "",
        "## Core Overhead & Cache Matrix (S0–S6)",
        "",
        "| ID | Setup | Achieved RPS | p50 (ms) | p95 (ms) | p99 (ms) | Internal Overhead p50 / p95 (ms) | Delta vs S0 p95 (ms) | Cache Hit | Error Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid in ("S0", "S1", "S2", "S3", "S4", "S5_0", "S5_30", "S5_60", "S6"):
        if sid not in sc:
            continue
        r = sc[sid]
        delta = r.get("delta_vs_s0_p95_ms", 0.0)
        lines.append(
            f"| **{sid}** | {r['label']} | {r['rps']:.1f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | "
            f"{r['overhead_p50_ms']:.2f} / {r['overhead_p95_ms']:.2f} | {delta:+.2f} | {r['cache_hit_rate']*100:.1f}% | {r['error_rate']*100:.2f}% |"
        )
    if "S7" in sc:
        s7 = sc["S7"]
        lines.extend([
            "",
            "## S7 — High-Concurrency SSE Streaming",
            f"- Concurrency: **{s7['concurrency']}** simultaneous streams · OK: **{s7['ok']}/{s7['concurrency']}** ({s7['error_rate']*100:.2f}% err)",
            f"- TTFT: p50 **`{s7['ttft_p50_ms']} ms`** / p95 **`{s7['ttft_p95_ms']} ms`** · Gateway RSS delta: **`+{s7['rss_delta_mb']} MB`**",
        ])
    if "S8" in sc:
        s8 = sc["S8"]
        lines.extend([
            "",
            "## S8 — Provider Outage & Circuit Breaker Failover",
            f"- Pre-outage provider: `{s8['pre_outage_provider']}` -> during full 503 outage: **{s8['succeeded_via_fallback']}/{s8['requests_during_outage']}** succeeded via fallback (**{s8['failed_requests']} failed**)",
            f"- Time to first fallback success: **`{s8['failover_time_ms']} ms`** · Primary circuit breaker state: **`{s8['primary_breaker_state']}`** (trips: `{s8['primary_breaker_trips']}`)",
        ])
    if "S9" in sc:
        s9 = sc["S9"]
        lines.extend([
            "",
            "## S9 — Client Disconnect Mid-Stream Upstream Cancellation",
            f"- Aborted trials: **{s9['trials']}** · Verified cancelled on mock provider side: **{s9['mock_cancelled_streams']}/{s9['trials']}** (**{s9['cancel_propagation_rate']*100:.1f}%**)",
        ])
    if "S10" in sc:
        lines.extend([
            "",
            "## S10 — Multi-Replica Scale-Out Curve (Full Guardrail Stack S4)",
            "",
            "| Replicas | Target RPS | Achieved RPS | p50 (ms) | p95 (ms) | Error Rate | Combined RSS (MB) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k in ("1", "2", "4"):
            rr = sc["S10"]["replicas"][k]
            lines.append(
                f"| {rr['replicas']} | {rr['target_rps']:.0f} | **{rr['rps']:.1f}** | {rr['p50_ms']:.2f} | {rr['p95_ms']:.2f} | {rr['error_rate']*100:.2f}% | {rr['rss_mb']:.1f} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sentinel S0-S10 open-loop benchmarks")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rate", type=float, default=40.0)
    parser.add_argument("--duration", type=float, default=2.2)
    parser.add_argument("--mock-latency-ms", type=float, default=15.0)
    parser.add_argument("--s7-streams", type=int, default=200)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--md", default=str(DEFAULT_MD))
    args = parser.parse_args()

    res = asyncio.run(
        run_all_benchmarks(
            repeats=args.repeats,
            rate=args.rate,
            duration_s=args.duration,
            mock_latency_ms=args.mock_latency_ms,
            s7_streams=args.s7_streams,
            smoke=args.smoke,
        )
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_markdown_report(res, Path(args.md))
    print(f"Benchmark report saved -> {out_p} and {args.md}")


if __name__ == "__main__":
    main()
