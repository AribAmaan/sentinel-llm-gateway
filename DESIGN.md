# Sentinel — Architecture & System Design Document

**Author:** Amaan Chandiwala · **Version:** 1.0.0 · **Status:** Implemented & Measured · **Portfolio Project 4**

---

## 1. Context & Honest Positioning

When an organization runs multiple LLM-powered applications (in this portfolio: **CI Doctor**, **Mnemo**, **IndicDoc**, and **Bahi**), calling providers directly fragments cost visibility, sends raw Indian PII directly to external APIs, duplicates prompt-injection defenses inconsistently, pays repeatedly for paraphrased prompts, ties application uptime to a single upstream provider, and prevents statistically sound model switching.

**Why not just use LiteLLM / Portkey / Helicone / Kong AI Gateway?**
Production teams should evaluate mature gateways first. Sentinel does **not** claim to be the first LLM gateway; it implements the core control & data plane from scratch so every systems trade-off is understood and empirically measured:

1. **CI-Gated Red-Team Suite:** Deterministic vulnerable-mock evaluation (`204` attacks across **11 categories** incl. abstract metaphors, multi-turn crescendo, and multimodal low-contrast OCR + `122` benign controls) with an automated ratchet that breaks Pull Requests if Attack Success Rate (ASR) regresses.
2. **Indian-Context Guardrails:** Checksum-verified Indian PII (Aadhaar Verhoeff, GSTIN base-36 reused from IndicDoc, PAN, UPI disambiguated from email/code, IFSC, Luhn cards, `+91` phone) with reversible in-memory streaming tokenization, plus Hindi / Marathi / Hinglish / romanized-Marathi prompt-injection layers.
3. **Accuracy-First Guarded Semantic Cache:** Strict tenant/system/tools/temperature/language scoping plus deterministic guards (numbers incl. Devanagari `०–९`, dates, multilingual negation polarity, named entities) eliminating high-similarity false hits.
4. **Statistical A/B Routing Experiments:** Consistent SHA-256 sticky hashing, pre-registration configs, Sample Ratio Mismatch (`chi-square`, `α = 0.001`), power-based sample sizing, and 2,000-resample percentile bootstrap confidence intervals.
5. **Platform Stack Depth:** Async Kafka event schema (`sentinel.requests.v1`) → Spark Structured Streaming idempotent upserts → SQL/Streamlit/web analytics, plus hardened Kubernetes manifests (Helm v3 + Kustomize + `kind`) comparing CPU vs in-flight-request HPA.

---

## 2. End-to-End Request Lifecycle & Failure Modes

```mermaid
flowchart TD
    C["Client / OpenAI SDK<br/>(IndicDoc · CI Doctor · Mnemo · Bahi)"] --> MW["Pure ASGI Security Middleware<br/>Strip spoofed x-sentinel-* · 413 body cap · Backpressure semaphore · In-flight gauge"]
    MW --> A["1. Auth + Tenant Policy<br/>HMAC-SHA-256 key hash · 30s TTL cache"]
    A --> L["2. Rate Limit + Budget Reserve<br/>Redis Lua dual token bucket (RPM+TPM)<br/>+ atomic micro-USD worst-case reservation"]
    L --> PII["3a. Input PII Redaction<br/>Checksum validators + optional NER<br/>Request-scoped in-memory PIITokenVault"]
    PII --> INJ["3b. Injection Defence (L1–L4 + Multimodal)<br/>L1 heuristics · L2 compiled TF-IDF+LR (+ optional ONNX)<br/>Metaphor · Crescendo (session) · RapidOCR · L3 canary"]
    INJ --> CACHE{"4. Guarded Cache<br/>Exact hash -> Embed -> ANN<br/>+ Numeric/Date/Neg/Entity guards"}
    CACHE -->|HIT| REPLAY["Release reservation · Record saved_usd<br/>Replay JSON or chunked SSE"]
    CACHE -->|MISS / BYPASS| ROUTE["5. In-Memory Router<br/>Alias map · A/B sticky hash<br/>Static / Cost / EWMA / Hedged · Circuit breaker"]
    ROUTE --> PROV["6. Provider Adapter<br/>OpenAI-compat / vLLM / Bedrock Converse / Mock<br/>3 timeouts (connect/TTFT/total) · Disconnect cancel"]
    PROV --> OUT["7. Output Guardrails + Unredact<br/>Canary · Secrets · Foreign PII · L5 tool allowlist · JSON schema<br/>StreamingUnredactor restores caller's own PII"]
    OUT --> ACC["8. Accounting + Reconcile<br/>Effective-dated model_prices · Actual tokens/cost"]
    ACC --> EV["9. Async Event Producer<br/>Bounded non-blocking queue -> Kafka / JSONL spool"]
    REPLAY --> EV
```

### Component Fail-Open vs Fail-Closed Matrix

| Step | Failure Mode | Default Behavior | Configurable? | Rationale |
|---|---|---|---|---|
| **Auth** | DB error / invalid / revoked key | **Fail closed (`401`)** | No | Never process unauthenticated traffic |
| **Body size & header check** | Payload > `max_body_bytes` | **Fail closed (`413`)** | Size cap | Prevent memory / token cost DoS |
| **Rate limit (RPM/TPM)** | Redis unreachable | **Fail open** (degraded flag) | Yes (`fail_open_rate_limit`) | Avoid full outage when plain Redis hiccups |
| **Budget reservation** | Redis unreachable | **Fail closed (`402`)** | Yes (`fail_open_budget`) | Protect against unbounded cloud LLM bills |
| **Input PII guard** | Detector exception | **Fail closed (`503`)** | Yes (`pii_fail_closed`) | Never leak unredacted PII silently |
| **Input injection guard** | L2 classifier exception | **Fail closed (`400`)** | Yes (`injection_fail_closed`) | Strict tenants block; shadow tenants can flag |
| **Exact + semantic cache** | Redis / embedder error | **Fail open (`bypass`)** | Always open | Cache is an optimization, never a hard SPOF |
| **Upstream provider** | `429` / `5xx` / timeout | **Retry -> Fallback -> CB open** | Yes (`routing` policy) | `4xx` caller errors pass back without fallback |
| **Output guard** | Violation mid-stream | **Stop stream + error event** | `block` / `redact` / `flag` | Prevents secret, canary, or undeclared tool leak |
| **Kafka / Telemetry** | Broker down / buffer full | **Drop + `events_dropped_total`** | Buffer size | Request path NEVER blocks on analytics |

---

## 3. Key Subsystem Design Decisions

### 3.1 Why Pure ASGI Middleware (Not `BaseHTTPMiddleware`)
Starlette's `BaseHTTPMiddleware` wraps streaming responses in an extra task/memory-channel bridge, adds per-request latency, and can obscure SSE cancellation propagation. Sentinel uses a pure ASGI middleware (`SecurityAndBackpressureMiddleware` in `src/sentinel/api/app.py`) to:
- Strip any client-supplied `x-sentinel-*` headers directly on `scope["headers"]` before routing.
- Enforce `max_body_bytes` on both `Content-Length` headers and actual streamed body bytes unconditionally on `POST`/`PUT`/`PATCH` (catches chunked uploads and spoofed small `Content-Length` headers).
- Hold `sentinel_inflight_requests` accurately across the *entire lifetime* of an SSE stream (critical for custom-metric Kubernetes HPA).
- Exempt `/healthz`, `/readyz`, and `/metrics` from the global backpressure semaphore so Kubernetes never restarts a busy pod.

### 3.2 Atomic Rate Limiting & Budget Reservation (`src/sentinel/limits/`)
- **Problem:** Non-atomic read-modify-write checks under concurrency let 40 simultaneous requests all read "spent = \$0.00 / cap = \$1.00" and blow past a tenant's monthly cap.
- **Solution:**
  - `token_bucket.lua`: dual RPM + TPM refill-and-consume script in Redis with post-call `mode = 'reconcile'` refunding overestimated tokens (and local `asyncio.Lock` parity when running single-node without Redis).
  - `budget.lua`: stores integer **micro-USD** (`1 USD = 1,000,000`) to avoid floating-point drift. Before the upstream call, Sentinel atomically reserves `tokens_in * p_in + effective_max_tokens * p_out`. After completion (or on cache hit / guardrail block / provider failure), `reconcile` idempotently releases `request_id`'s reservation and commits actual spend. Daily cap rejection rolls back the monthly reservation.

### 3.3 Streaming Reversible PII Unredaction (`src/sentinel/guard/pii/stream_unredact.py`)
- Input PII is replaced with deterministic request-scoped placeholders (`[AADHAAR_1]`, `[PHONE_IN_1]`). Plaintext lives solely inside `PIITokenVault` (cleared in `finally:`, excluded from `__repr__`, never persisted or emitted to Kafka).
- **Ordering invariant:** Output guardrails run **before** `StreamingUnredactor` restores the caller's own PII. Thus caller placeholders pass safely, while any *unexpected* raw PII/PAN/Aadhaar/secret emitted by the model is caught and blocked.
- **Chunk splitting:** `StreamingUnredactor` precomputes the exact set of proper prefixes of active placeholders. Normal brackets (`[docs](...)`, `[mock/fast]`, `[123`) flush with **zero delay**; only genuine partial prefixes like `[PHONE_IN_` pause until the closing `]` arrives or stream `flush()` runs. Verified via Hypothesis property testing across arbitrary 1–9 char splits.

### 3.4 Guarded Semantic Cache (`src/sentinel/cache/`)
- **Why guards beat threshold tuning alone:** On 45 hard-negative pairs differing only by an amount (`500` vs `5000`), negation (`chahiye` vs `nahi chahiye`), date (`01/04/2026` vs `15/04/2026`), or entity (`Maharashtra` vs `Gujarat`), raw cosine similarity is routinely `> 0.85` (resulting in `82.2%` hard-negative false-hit rate at `threshold = 0.72`!).
- **Solution:** Scope key `tenant_id|alias|system_hash|tools_hash|temp_bucket|language` (plus opt-in `allow_cross_lingual: bool = False`, defaulting to `False` for response-language safety) + vectorized cosine ANN + 4 deterministic guards (`numeric`, `date`, `negation`, `entity`). Plus mandatory bypass on PII, tools, high temperature (`> 0.3`), time-sensitive EN/HI/MR/Hinglish keywords, and failed output guardrails (prevents cache poisoning).

### 3.5 Why Kafka + Spark (Honest Scale Note)
At early-stage single-node scale, writing aggregates directly to Postgres (or using Prometheus + DuckDB) is operationally far simpler than Kafka + Spark Structured Streaming. Sentinel includes the full `sentinel.requests.v1` → PySpark Structured Streaming (`10m` watermark + `dropDuplicates(['request_id', 'ts'])` + `1m` tumbling windows + staging-table `ON CONFLICT DO UPDATE` upsert + Parquet sink) pipeline explicitly to demonstrate **replayable, multi-consumer distributed analytics** — while keeping `SENTINEL_KAFKA_ENABLED=false` clean so the gateway runs with zero broker dependency.

---

## 4. Scaling Plan: What Changes at 100× Traffic?

| Dimension | Current (v1.0 Demo / Single-Region) | At 100× Traffic (~10k–20k req/s) |
|---|---|---|
| **Gateway pods** | 2–10 stateless Uvicorn pods (`1` worker/pod = 1 core) | Multi-AZ Deployment (50–200 pods) scaled via KEDA on `sentinel_inflight_requests` + CPU fallback |
| **Rate limit & budgets** | Single Redis instance (Lua scripts) | Redis Cluster sharded by `{tenant_id}` hash tag (keeps tenant keys co-located for atomic Lua) |
| **Semantic cache** | Per-pod in-memory NumPy matrix + Redis exact cache | Shared vector index (Redis Stack HNSW / Qdrant / pgvector with tenant partition key) |
| **L2 classifier & embeddings** | Compiled pure-Python sparse lookup (`246.8 KB`, `0.537 ms/req`) + optional `onnxruntime` cross-encoder hook + `rapidocr-onnxruntime` OCR + `@lru_cache` embedder (`0.81 ms/req`) | Dedicated micro-batched ONNX Runtime / Triton sidecar or GPU inference pool (DeBERTa-v3 + multilingual MiniLM) |
| **Control plane DB** | Single Postgres (SQLite WAL locally) + TTL caches for API keys, prices, and active experiments (`5 s`, write-invalidated) | Managed Postgres (primary + read replicas), key table broadcast/cached with pub-sub invalidation on revoke |
| **Streaming analytics** | Single-node Redpanda + Spark local mode | Multi-broker MSK/Kafka (partitioned by `tenant_id`, RF=3) → EMR/Kubernetes Spark operator → ClickHouse/Iceberg + Postgres serving layer |
| **Multi-region failover** | Provider-level circuit breaker + fallback | Geo-DNS active-active regions with cross-region Bedrock/vLLM capacity pools |
