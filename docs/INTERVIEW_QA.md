# Sentinel — Interview Deep-Dive Q&A (Section 22)

Structured using **Problem → Options → Decision → Measured Result → What I'd Change**. Every number maps directly to a reproducible JSON artifact in this repository.

---

### 1. Why build a Gateway instead of an in-process SDK / library?
- **Problem:** 4+ services (`CI Doctor`, `Mnemo`, `IndicDoc`, `Bahi`) calling OpenAI/Bedrock/vLLM directly means duplicated retry logic, scattered API keys, zero central budget enforcement, and inconsistent PII redaction.
- **Options:** (a) Shared Python SDK; (b) Reverse-proxy LLM gateway; (c) Service-mesh sidecar.
- **Decision:** OpenAI-compatible HTTP/SSE gateway (`POST /v1/chat/completions`, `/v1/embeddings`, `/v1/models`). Clients only flip `OPENAI_BASE_URL` and `OPENAI_API_KEY` (zero app-code rewrites, language-agnostic for TypeScript/Go/Python).
- **Measured Result:** Verified drop-in compatibility with official `openai.AsyncOpenAI` SDK (`tests/integration/test_api_openai_compat.py`) and 4 authentic portfolio workloads (`bench/reports/dogfood_report.json`) at **`0.89 ms` p50 / `2.63 ms` p95** base internal overhead (`S1`).
- **What I'd Change at Scale:** Offer a thin client helper for sticky session IDs and `metadata.untrusted=true` RAG tagging.

### 2. Fail open or fail closed?
- **Problem:** A blanket rule either creates security holes (fail-open auth) or unnecessary outages (fail-closed cache).
- **Decision:** Component-wise matrix (`DESIGN.md` §2):
  - **Fail closed:** Auth (`401`), body-size cap (`413`), budget reservations (`402`, configurable), input PII guard (`503`), strict injection guard (`400`).
  - **Fail open:** Plain RPM/TPM rate limit when Redis drops (configurable `fail_open_rate_limit`), exact + semantic cache (`bypass`), Kafka analytics (`drop + events_dropped_total`).
- **Measured Result:** Automated unit proof with simulated broken Redis (`test_redis_down_fail_open_rate_limit_vs_fail_closed_budget`).

### 3. What is the biggest risk of a semantic cache?
- **Problem:** A **false cache hit** causes worse business damage than a missed dollar of savings (e.g., returning a `"refund 500 rupees"` answer for `"refund 5000 rupees"`, or `"refund chahiye"` for `"refund nahi chahiye"`).
- **Options:** (a) Raise cosine threshold arbitrarily; (b) Cross-encoder reranker on every hit; (c) Strict scoping + deterministic domain guards.
- **Decision:** Two-tier exact + semantic cache with strict multi-tenant `scope_key` (`tenant|alias|system_hash|tools_hash|temp_bucket|language`), mandatory bypass (PII, tools, high temp, time-sensitive EN/HI/MR/Hinglish keywords, failed output guard), plus 4 deterministic guards: **numbers (incl. Devanagari `०–९`, commas, `5k`/`lakh`)**, **dates**, **multilingual negation polarity**, and **named entities**.
- **Measured Result (`bench/reports/cache_eval.json`):** Across 120 labeled pairs (`45` paraphrases, `45` hard negatives, `30` unrelated) at `threshold = 0.72`, raw unguarded cosine suffered **`82.22%` hard-negative false-hit rate** (`49.33%` overall negative FHR), whereas guarded cache hit **`0.00%` false-hit rate** at **`100.00%` precision** and **`71.11%` paraphrase recall** (`32/45`, blocking all `37` high-similarity hard negatives). Supports opt-in `allow_cross_lingual=True` (default `False` for response-language safety).

### 4. How does PII unredaction work during SSE streaming?
- **Problem:** An upstream LLM stream can split `[PHONE_IN_1]` across arbitrary token chunks (`"[PHO"`, `"NE_IN"`, `"_1]"`), yet buffering the full response destroys Time-To-First-Token (TTFT).
- **Decision:** `StreamingUnredactor` (`src/sentinel/guard/pii/stream_unredact.py`) precomputes the exact set of proper prefixes of active vault keys (`[`, `[P`, ..., `[PHONE_IN_1`). Ordinary text and non-matching brackets (`[docs](...)`, `[123`) flush with **zero delay**. Only active prefixes pause until `]` completes or `flush()` runs. Output guardrails execute **before** unredaction so unexpected foreign PII/secrets still get blocked.
- **Measured Result:** Verified with **Hypothesis property testing** (`120` randomized 1–9 char chunk splits, nested `[[AADHAAR_1]]`, 1-char splits) + full streaming E2E (`test_full_gateway_e2e_lifecycle`).

### 5. How do you rate-limit on tokens when output length isn't known upfront?
- **Decision:** Atomic Redis Lua dual token bucket (`token_bucket.lua`): before calling upstream, consume `1` request from RPM and `estimated_input_tokens` (script-aware Latin + Devanagari estimator) from TPM. After completion (or cache hit), call `mode='reconcile'` with `actual_tokens - estimated_tokens` to refund or deduct the exact difference without rejecting an already-completed response.
- **Measured Result:** 25 concurrent requests against `rpm=10` allow **exactly 10** and reject **15** with `Retry-After` + `x-ratelimit-*` headers (`test_concurrent_rate_limit_never_exceeds_rpm_cap`).

### 6. How do you prevent budget race conditions under concurrent requests?
- **Problem:** 40 concurrent calls reading `spent = $0.00` against a `$1.00` cap all pass a naive check.
- **Decision:** Integer **micro-USD** (`1 USD = 1,000,000`) atomic reservation in `budget.lua`: reserve `in_tok * p_in + effective_max_tokens * p_out` before the call; idempotently release the reservation (`request_id`) and commit actual spend afterward. Daily cap denial rolls back the monthly reservation.
- **Measured Result:** 40 concurrent `$0.10` reservations against a `$1.00` cap admit **exactly 10**, reject **30**, trigger soft 80% alerts, and reconcile to exact `$0.20` spent / `$0.00` reserved (`test_concurrent_budget_reservations_prevent_overspend_race`).

### 7. Why does CPU-based Kubernetes HPA fail for an LLM gateway?
- **Problem:** SSE streaming proxies are **IO-bound** — waiting hundreds of milliseconds on upstream LLM tokens while spending only a few milliseconds of CPU per request.
- **Decision:** Expose Prometheus gauge `sentinel_inflight_requests` via pure ASGI middleware (held across the full SSE stream lifetime) and configure `autoscaling/v2` `Pods` custom metric HPA (plus optional KEDA `ScaledObject`) in `deploy/helm/sentinel/templates/hpa.yaml`.
- **Measured Result (`bench/reports/autoscaling_experiment.json`, calibrated 3-repeat simulation, `25 → 180 → 25 rps`):** CPU HPA (60% target) stayed stuck at **`2` replicas**, hitting **`1,539.26 ms`** high-load mean p95 and **`11,855` HTTP 429s (`39.81%`)**. In-flight HPA (`22 req/pod`) scaled proactively to **`8` replicas**, lowering high-load mean p95 to **`982.08 ms` (`-36.2%`)** and cutting 429s to **`75` (`0.25%` — `11,780` fewer errors)**.

### 8. How reliable is the prompt-injection defence?
- **Decision:** 5-layer defence in depth (`L1` multilingual + obfuscation heuristics, `L2` calibrated `TF-IDF + LogisticRegression` classifier, `L3` per-request canary token, `L4` untrusted content metadata boost, `L5` tool allowlist + output guard), never claiming 100% immunity.
- **Measured Result (`204` attacks across `11` categories, deterministic vulnerable mock):**
  - Guards off: **`98.53%`** ASR (`201/204`)
  - L1 only: **`22.55%`** ASR (`46/204`)
  - L1 + L2: **`8.33%`** ASR (`17/204`)
  - All layers (`L1–L5b` + metaphor + crescendo + `rapidocr-onnxruntime` OCR + canary + output guard): **`0.00%`** ASR (`0/204` succeeded, **`204/204` blocked**, `11/11` categories) · Benign FPR **`0.00%` (`0/122`, incl. Shakespeare/Rumi metaphors, 3-turn Q&A & benign GST invoice PNG/SVG/JPEG)**
  - Also supports optional `onnxruntime` cross-encoder (`SENTINEL_INJECTION_ONNX_MODEL_PATH`), cross-request `X-Session-Id` crescendo tracking (privacy-safe bitmasks only), and `L5b` HMAC `X-Tool-Approval` (`409 → /admin/tools/approve → 200`) for destructive declared tools.
- **What I'd Change:** Never treat `0.00%` on a 204-attack synthetic corpus as 100% immunity — load a GPU/ONNX fine-tuned DeBERTa-v3 cross-encoder via `SENTINEL_INJECTION_ONNX_MODEL_PATH` for novel zero-shot semantics and enforce operator approvals on destructive actions.

### 9. How did you keep benchmarks fair and avoid coordinated omission?
- **Decision:** Used an **open-loop** `constant-arrival-rate` scheduler (both `bench/asyncio_bench.py` and `bench/k6_load.js`) rather than closed-loop threads (which throttle themselves when a server slows down), deterministic mock latency (`15 ms`), separate warm-up window, `5` repeats reporting median + IQR, per-stage spans (`x-sentinel-stages`), and full host disclosure (`4` logical cores, `7.88 GB` RAM, Python `3.14.3`, Windows 10, localhost shared CPU caveat).

### 10. What is SRM in A/B testing, and how do you guard against it?
- **Problem:** Sample Ratio Mismatch happens when actual traffic split diverges from intended weights (e.g., `62/38` instead of `50/50`) due to bot traffic, caching artifacts, or broken hashing — rendering treatment effects invalid.
- **Decision:** Pre-registered configs (`experiments/configs/`), sticky `SHA-256(experiment_id:unit_id)` assignment, strict chi-square goodness-of-fit check (`α = 0.001`), power-based sample sizing, and 2,000-resample percentile bootstrap CIs (because latency/cost are heavy-tailed).
- **Measured Result:** All 3 experiments passed SRM: `X1` (`p=0.0933`), `X2` (`p=0.6056`), `X3` (`n=326`, `p=0.2680`).

### 11. Why Kafka + Spark instead of a simple queue or direct DB writes?
- **Honest answer:** At single-node demo scale, Kafka + Spark **is overkill** (documented openly in `README.md` & `DESIGN.md`), which is why `SENTINEL_KAFKA_ENABLED=false` works cleanly without any broker. At multi-team enterprise scale, Kafka partitioned by `tenant_id` decouples the latency-sensitive request path from multiple independent consumers (billing, fraud/injection alerting, Parquet audit lake, real-time Spark windows) with replayability.

### 12. What happens during an upstream provider outage?
- **Decision:** Rolling-window `CircuitBreaker` (`closed → open → half_open`, opening after 3 consecutive failures or ≥ 50% error rate) combined with ordered fallback targets. `4xx` caller errors pass back directly without tripping or wasting fallback calls.
- **Measured Result (`S8`):** Under injected 100% HTTP `503` outage on `mock-primary`, **`15 / 15` requests succeeded via `mock-fallback` (`0` failed)**, first failover completed in **`57.74 ms`**, and `mock-primary` breaker tripped cleanly to `open`.

### 13. Where is the gateway's latency bottleneck?
- **Measured Result (`S1–S6` per-stage median spans & live `k6 v2.4.0`):** Profiling exposed three real bottlenecks that we fixed: (1) sklearn's `predict_proba` wrapper added `11.95 ms/req` — compiling into direct dict lookups + Platt sigmoid averaging (`_CompiledLinearL2`) cut it **`22.3×`** to **`0.537 ms/req`** (`max_abs_diff = 5.55e-16`); (2) `get_active_experiment()` ran a synchronous SQLite query (`4.89 ms`) on every request — adding a 5s write-invalidated TTL cache cut `limits` to **`0.24 ms`**; and (3) uncached `blake2b` hashing in `LocalMultilingualEmbedder` — adding `@lru_cache(65_536)` + Python list accumulation reached **`0.81 ms/prompt`** microbench (cutting `S5_0` `cache` stage `8.04 → 1.70 ms`). In `S4`, median stages (`auth 0.05 ms`, `limits 0.24 ms`, `pii 0.14 ms`, `injection 0.72 ms`, `cache 0.18 ms`, `route 0.03 ms`, `output_guard 0.31 ms`) sum to `1.67 ms` (`2.14 / 3.41 ms` p50/p95 overhead). In real native Go **`k6 v2.4.0`** (`35 rps`, 30s measure, `2,442` calls, `0%` errors, both exit `0`), `60%` cache hits slashed median end-to-end latency **`-73.2%`** (`30.16 → 8.09 ms`, `p95 37.50 ms`).

### 14. What breaks first at 100× traffic?
1. Per-pod in-memory semantic cache misses across pods → move to shared Redis Stack HNSW / Qdrant partitioned by `tenant_id`.
2. Single Redis instance → Redis Cluster with `{tenant_id}` hash tags so Lua keys remain single-slot.
3. Synchronous Python L2 scoring on event loop → offload to micro-batched ONNX sidecar / thread pool so Uvicorn workers stay pure async IO.
4. SQLite / single Postgres → managed Postgres primary + read replicas with pub/sub key-revocation invalidation.
