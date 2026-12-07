# Sentinel Benchmark Report (Open-Loop S0–S10)

- **Timestamp (UTC):** `2026-12-07T11:45:46.988482+00:00`
- **Host:** `Windows-10-10.0.19045-SP0` · `4` logical cores · `7.88 GB` RAM · Python `3.14.3`
- **Method:** Open-loop `constant-arrival-rate` (`35.0 req/s`), fixed mock latency `15.0 ms`, separate warm-up, `5` repeats (median & IQR reported).
- **Honest Limitation:** Measured on a single host machine with deterministic mock provider; load generator shares localhost CPU with gateway.

## Core Overhead & Cache Matrix (S0–S6)

| ID | Setup | Achieved RPS | p50 (ms) | p95 (ms) | p99 (ms) | Internal Overhead p50 / p95 (ms) | Delta vs S0 p95 (ms) | Cache Hit | Error Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **S0** | Direct client -> mock provider (reference) | 34.8 | 35.92 | 43.46 | 46.05 | 0.00 / 0.00 | +0.00 | 0.0% | 0.00% |
| **S1** | Gateway passthrough (auth only) | 34.5 | 36.92 | 55.29 | 62.80 | 0.89 / 2.63 | +11.83 | 0.0% | 0.00% |
| **S2** | + Rate limit (RPM/TPM) + budget reservation | 34.5 | 39.69 | 61.13 | 70.46 | 1.29 / 2.27 | +17.67 | 0.0% | 0.00% |
| **S3** | + Indian PII redaction + L1 injection heuristics | 34.6 | 38.04 | 63.39 | 73.20 | 1.38 / 3.59 | +19.93 | 0.0% | 0.00% |
| **S4** | + L2 ML injection classifier + L3 canary + output guard | 34.5 | 37.28 | 41.36 | 44.20 | 2.14 / 3.41 | -2.10 | 0.0% | 0.00% |
| **S5_0** | + Guarded semantic cache (0% hit workload) | 34.6 | 35.60 | 42.20 | 61.89 | 3.20 / 5.29 | -1.25 | 0.0% | 0.00% |
| **S5_30** | + Guarded semantic cache (30% hit workload) | 34.7 | 35.31 | 45.11 | 53.35 | 3.42 / 7.16 | +1.65 | 32.1% | 0.00% |
| **S5_60** | + Guarded semantic cache (60% hit workload) | 35.2 | 8.50 | 39.54 | 43.48 | 1.91 / 5.94 | -3.92 | 64.3% | 0.00% |
| **S6** | + Async Kafka/spool event pipeline (full stack, 0% hit) | 34.5 | 37.29 | 53.86 | 61.49 | 2.12 / 4.95 | +10.40 | 0.0% | 0.00% |

## S7 — High-Concurrency SSE Streaming
- Concurrency: **200** simultaneous streams · OK: **200/200** (0.00% err)
- TTFT: p50 **`885.19 ms`** / p95 **`1484.45 ms`** · Gateway RSS delta: **`+44.99 MB`**

## S8 — Provider Outage & Circuit Breaker Failover
- Pre-outage provider: `mock-primary` -> during full 503 outage: **15/15** succeeded via fallback (**0 failed**)
- Time to first fallback success: **`57.74 ms`** · Primary circuit breaker state: **`open`** (trips: `1`)

## S9 — Client Disconnect Mid-Stream Upstream Cancellation
- Aborted trials: **12** · Verified cancelled on mock provider side: **12/12** (**100.0%**)

## S10 — Multi-Replica Scale-Out Curve (Full Guardrail Stack S4)

| Replicas | Target RPS | Achieved RPS | p50 (ms) | p95 (ms) | Error Rate | Combined RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 45 | **44.6** | 36.86 | 68.29 | 0.00% | 255.1 |
| 2 | 85 | **83.5** | 35.30 | 67.79 | 0.00% | 453.3 |
| 4 | 140 | **137.3** | 36.10 | 46.84 | 0.00% | 850.3 |
