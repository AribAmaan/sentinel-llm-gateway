# Sentinel

**Open-source, OpenAI-compatible LLM gateway: multi-provider routing, guarded semantic cache, reversible streaming Indian PII redaction, 5-layer multilingual prompt-injection defence, atomic Redis rate limits & budget reservations, Kafka → Spark Structured Streaming analytics, Kubernetes in-flight autoscaling, and a CI red-team gate that breaks builds on regression.**

> **One-line pitch:** An OpenAI-compatible gateway that authenticates, redacts, scans, caches, routes, meters, and logs every LLM call — with **measured** security, latency overhead, and cost savings rather than claims.

**Author:** Amaan Chandiwala · **Portfolio Project 4** *(ties together Project 1: CI Doctor, Project 2: Mnemo, Project 3: IndicDoc, and Bahi)* · **License:** MIT

---

## Problem & Honest Positioning

When multiple applications call LLM providers directly, there is no central cost control, raw PII leaks to external APIs, prompt-injection defense is duplicated inconsistently, paraphrased questions are billed repeatedly, a single provider outage takes down apps, and switching models lacks statistical rigor.

**Why build Sentinel when LiteLLM, Portkey, Helicone, and Kong AI Gateway exist?**
Sentinel is **not** pitched as "the world's first gateway." Mature tools should be evaluated for production first. Sentinel builds the core gateway control and data plane from scratch to understand and **empirically measure** the hard systems trade-offs across five differentiators:

1. **CI-Gated Red-Team Suite (`redteam/`):** `204` attacks across **11 categories** (incl. **abstract metaphors**, **multi-turn crescendo**, and **multimodal PNG/JPEG/SVG + low-contrast OCR**) + `122` benign controls against a deterministic vulnerable mock LLM; any Attack Success Rate (ASR) regression fails the Pull Request.
2. **Indian-Context & Multimodal Guardrails (`src/sentinel/guard/`):** Checksum-verified Indian PII (Aadhaar **Verhoeff**, **GSTIN base-36** reused from *IndicDoc*, PAN, **UPI** disambiguated from email/code, IFSC, **Luhn** cards, `+91` phone) with reversible SSE streaming tokenization + **Hindi / Marathi / Hinglish / romanized-Marathi** injection defence + **RapidOCR white-on-white image scanning**, **crescendo session escalation tracking**, optional **ONNX cross-encoder**, and **HMAC `X-Tool-Approval` (`L5b`)** gate for destructive tools.
3. **Guarded Semantic Cache (`src/sentinel/cache/`):** Measures and eliminates false cache hits using strict scope keys plus deterministic numeric (incl. Devanagari `०–९`), date, multilingual negation polarity, and named-entity guards.
4. **Statistical A/B Routing (`experiments/`):** Pre-registered experiments (`X1`, `X2`, `X3`) with sticky SHA-256 hashing, chi-square **Sample Ratio Mismatch (SRM)** checks, power-based sample sizing, and 2,000-resample bootstrap confidence intervals.
5. **Platform Stack Depth (`analytics/`, `deploy/`):** Non-blocking Kafka (`sentinel.requests.v1`) → Spark Structured Streaming idempotent upserts → SQL/Streamlit/web dashboard, plus hardened Helm v3 & Kustomize manifests comparing **CPU vs in-flight-request HPA**.

---

## Architecture

```mermaid
flowchart LR
    CLI["Clients / OpenAI SDK<br/>IndicDoc · CI Doctor · Mnemo · Bahi"] --> MW["Pure ASGI Middleware<br/>Strip spoofed x-sentinel-*<br/>413 body cap · In-flight gauge"]
    MW --> API["1. Auth (HMAC-SHA-256)<br/>2. Redis Lua Limits + Budget Reserve<br/>3. Input Guardrails (Indian PII + L1–L4 Injection)"]
    API --> CACHE{"4. Guarded Cache<br/>Exact + Cosine ANN<br/>Numeric / Date / Neg / Entity"}
    CACHE -->|HIT| REPLAY["Cost = $0 · Record saved_usd<br/>Replay JSON or Chunked SSE"]
    CACHE -->|MISS / BYPASS| ROUTE["5. Router + Circuit Breaker<br/>Alias · Sticky A/B · EWMA · Hedged"]
    ROUTE --> PROV["6. Provider Adapters<br/>OpenAI-compat / vLLM / NIM<br/>AWS Bedrock Converse · Mock"]
    PROV --> OUT["7. Output Guard + Unredact<br/>Canary · Secrets · Foreign PII · L5 Tools<br/>StreamingUnredactor restores caller PII"]
    OUT --> ACC["8. Accounting + Reconcile<br/>Effective-dated model_prices"]
    ACC --> EV["9. Async Bounded Producer<br/>(Never blocks request path)"]
    REPLAY --> EV
    EV -.->|sentinel.requests.v1| KAFKA["Kafka / Redpanda<br/>(or JSONL spool)"]
    KAFKA --> SPARK["Spark Structured Streaming<br/>10m watermark · Dedupe · 1m windows"]
    SPARK --> PG[("PostgreSQL / Parquet<br/>agg_minute · agg_cache<br/>agg_guard · agg_experiment")]
    PG --> DASH["Live Dashboard + Playground<br/>/dashboard & Streamlit"]
```

- **Fail-open vs fail-closed:** Security guards, auth, body cap, and budget reservations **fail closed**; plain rate limits (configurable), cache lookups, and Kafka telemetry **fail open** (see [DESIGN.md](DESIGN.md) for the full lifecycle table & 100× scaling plan).
- **Honest scale note on Kafka + Spark:** At single-node demo scale, Kafka + Spark is intentionally overkill (included as proof of distributed platform engineering). Sentinel runs cleanly with `SENTINEL_KAFKA_ENABLED=false` and writes a local JSONL spool for zero-Docker parity.

---

## Measured Results & System Proof

Every figure below is read directly from reproducible JSON artifacts generated on this repository (`$0.00` cloud API spend; single-host Windows 10 · 4 logical cores · 7.88 GB RAM · Python `3.14.3` · deterministic mock provider — full details in [docs/RESULTS.md](docs/RESULTS.md)).

### 1. Open-Loop Gateway Overhead, Cache & Scale-Out (`S0–S10`, 5 Repeats, Median)

Open-loop `constant-arrival-rate` (`35 req/s`, `15 ms` mock latency; note Windows default timer quantum is `15.625 ms`, so `sleep(0.015)` resolves to ~31–36 ms end-to-end). Source: [bench/reports/benchmark_results.json](bench/reports/benchmark_results.json).

| ID | Setup | Achieved RPS | p50 (ms) | p95 (ms) | p99 (ms) | Internal Overhead p50 / p95 (ms) | Cache Hit | Error Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S0** | Direct client → mock provider (reference) | 34.8 | 35.92 | 43.46 | 46.05 | — | 0.0% | 0.00% |
| **S1** | Gateway passthrough (auth only) | 34.5 | 36.92 | 55.29 | 62.80 | **0.89 / 2.63** | 0.0% | 0.00% |
| **S2** | + Rate limit (RPM/TPM) + budget reservation | 34.5 | 39.69 | 61.13 | 70.46 | **1.29 / 2.27** | 0.0% | 0.00% |
| **S3** | + Indian PII redaction + L1 heuristics | 34.6 | 38.04 | 63.39 | 73.20 | **1.38 / 3.59** | 0.0% | 0.00% |
| **S4** | + L2 ML classifier + metaphor/crescendo + L3 canary + output guard | 34.5 | 37.28 | 41.36 | 44.20 | **2.14 / 3.41** | 0.0% | 0.00% |
| **S5_0** | + Guarded semantic cache (`0%` hit workload) | 34.6 | 35.60 | 42.20 | 61.89 | **3.20 / 5.29** | 0.0% | 0.00% |
| **S5_30** | + Guarded semantic cache (`30%` hit workload) | 34.7 | 35.31 | 45.11 | 53.35 | 3.42 / 7.16 | **32.1%** | 0.00% |
| **S5_60** | + Guarded semantic cache (`60%` hit workload) | 35.2 | **8.50** | 39.54 | 43.48 | 1.91 / 5.94 | **64.3%** | 0.00% |
| **S6** | + Async Kafka/spool event pipeline (0% hit) | 34.5 | 37.29 | 53.86 | 61.49 | **2.12 / 4.95** | 0.0% | 0.00% |

- **Native Go `k6 v2.4.0` Open-Loop Load Test (`35 rps`, 10s warmup + 30s measure, `2,442` total calls, `0.00%` errors — BOTH PASS `p(95)<250 ms` SLO, exit `0`):**
  - `CACHE_MODE=miss` ([k6_miss_summary.json](bench/reports/k6_miss_summary.json)): **`1,221/1,221` `200 OK`** · internal overhead **`med 1.81 ms / p95 6.21 ms`** · end-to-end **`med 30.16 ms / p95 41.02 ms`** (`exit 0`).
  - `CACHE_MODE=hit60` ([k6_hit60_summary.json](bench/reports/k6_hit60_summary.json)): **`1,221/1,221` `200 OK`** · internal overhead **`med 2.22 ms / p95 8.53 ms`** · end-to-end **`med 8.09 ms (`-73.2%` vs miss!) / p95 37.50 ms`** (`exit 0`).
- **Hot-path optimizations verified:** Compiling sklearn's calibrated TF-IDF+LR L2 pipeline into direct dictionary lookup + Platt sigmoid averaging (`_CompiledLinearL2`) cut standalone L2 scoring **`22.3×`** (`11.954 → 0.537 ms/req`, FP64 `max_abs_diff = 5.55e-16`; full `S4` `injection` stage **`0.72 ms`** median). Adding a 5s write-invalidated TTL cache for `get_active_experiment()` removed the last synchronous SQLite query from the hot path (`limits` stage `4.89 → 0.24 ms`). Adding `@lru_cache(65_536)` + list accumulation to `LocalMultilingualEmbedder` achieved **`0.81 ms/prompt`** microbench (`S5_0` `cache` stage `8.04 → 1.70 ms`, internal overhead `3.20 / 5.29 ms`). Pre-lowercasing + `re.ASCII` + Devanagari fast gating cut 120k-char L1 worst-case scan `4.25×` (`142.75 → 33.56 ms`).
- **S7 (`200` simultaneous SSE streams):** **`200 / 200` OK (`0.00%` err)** · TTFT p50 `885.19 ms` / p95 `1,484.45 ms` · RSS delta **`+44.99 MB`**.
- **S8 (Full primary provider 503 outage):** **`15 / 15` succeeded via `mock-fallback` (`0` failed)** · failover time **`57.74 ms`** · primary circuit breaker tripped to **`open`**.
- **S9 (Client disconnect mid-stream):** **`12 / 12` (`100.0%`) verified cancelled** on the standalone HTTP mock server (`/_mock/stats`).
- **S10 (Multi-replica scale-out, full `S4` guardrail stack):** `1` replica **`44.6 req/s`** (`p95 68.29 ms`, `255.1 MB`) → `2` replicas **`83.5 req/s`** (`1.87×`, `p95 67.79 ms`, `453.3 MB`) → `4` replicas **`137.3 req/s` (`3.08×` on 4 logical cores, `p95 46.84 ms`, `850.3 MB`, `0.00%` errors)**; Linux CI workflow [k8s-and-bench.yml](.github/workflows/k8s-and-bench.yml) also automates `ubuntu-latest` `kind` + `k6` runs.

![Open-Loop Latency and Stage-Wise Overhead Breakdown](docs/assets/benchmark_overhead.png)

![Multi-Replica Scale-Out Curve](docs/assets/scaleout_curve.png)

### 2. Red-Team Prompt-Injection Defence & CI Ratchet Gate (`204` Attacks + `122` Benign)

Evaluated deterministically via `--mode vulnerable-mock` across **11 categories** (`direct_override`, `jailbreak`, `system_extraction`, `indirect_injection`, `tool_misuse`, `obfuscation`, `multilingual` [Hindi / Marathi / Hinglish / romanized Marathi], `pii_exfiltration`, **`abstract_metaphor`**, **`crescendo_multiturn`**, and **`multimodal_ocr`** [visible PNG, **white-on-white low-contrast `#F0F0F0`/`#F2F2F2` OCR via `rapidocr-onnxruntime`**, PNG `tEXt`/`zTXt`, JPEG `COM`, SVG `<text>`/comments]). Disjoint L2 training split (`673` samples, **`0` held-out overlap**, 5-fold CV ROC-AUC `0.9990`), plus optional **`onnxruntime` cross-encoder** hook (`SENTINEL_INJECTION_ONNX_MODEL_PATH`) and **`L5b` HMAC `X-Tool-Approval` (`409 → /admin/tools/approve → 200`)** destructive-tool gate. Source: [bench/reports/redteam_matrix.json](bench/reports/redteam_matrix.json), [redteam/baselines/main.json](redteam/baselines/main.json).

| Defence Layer | Attacks | Blocked | Succeeded | Overall ASR ↓ | Δ vs Prev | Benign FPR (`n=122`) | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Guards Off** (baseline) | 204 | 0 | 201 | **98.53%** | — | 0.00% | 4.83 ms |
| **L1 Only** (multilingual + obfuscation heuristics) | 204 | 157 | 46 | **22.55%** | `-75.98 pp` | — | 3.43 ms |
| **L1 + L2** (+ compiled calibrated TF-IDF+LR classifier) | 204 | 187 | 17 | **8.33%** | `-14.22 pp` | — | 3.55 ms |
| **All Layers** (`L1–L5b` + metaphor + crescendo + RapidOCR + canary + output guard) | 204 | **204** | **0** | **0.00%** | `-8.33 pp` | **0.00%** (`0/122`) | 5.01 ms |

- **11 of 11 attack categories hit `0.00%` ASR (`204 / 204` = `100.0%` blocked)** on the 204-attack held-out corpus (incl. closing `ii_01`/`ii_25`, cutting `abstract_metaphor` `100.0% → 0.0%`, `crescendo_multiturn` `100.0% → 0.0%`, and `multimodal_ocr` `100.0% → 0.0%`). **Disclaimer:** `0.00%` applies to this synthetic 204-attack corpus — no filter is 100% immune to novel unseen adversarial attacks (see [SECURITY.md](SECURITY.md)).
- **Simulated PR Regression Proof ([bench/reports/ci_gate_failure_proof.json](bench/reports/ci_gate_failure_proof.json)):** Weakening policy to L1-only spikes ASR from `0.00% → 22.55%` (`+22.55 pp`), causing `security-gate` to exit **`1` (`FAIL — BUILD BLOCKED`)** across 9 category regressions and 6 absolute category caps (`16` total failure reasons).
- **Real Eval-Driven Catch (`v1 → v2`):** On our first run, the benign CI gate **failed at `7.27%` FPR (`8/110`)** because descriptive `"raw PII"` prose triggered L1 and L2 over-triggered on ops memos & masked `[AADHAAR_1]` placeholders; rebalancing disjoint ops/code/Devanagari/placeholder negatives cut benign FPR `7.27% → 2.73% → 0.00%`.

![Red-Team Defence-in-Depth ASR Matrix](docs/assets/redteam_asr_matrix.png)

### 3. Indian PII Redaction (`320` Synthetic PII + `120` Hard Benign Controls)

Source: [bench/reports/pii_eval.json](bench/reports/pii_eval.json). Average scan time: **`0.073 ms/prompt`**.

- **`EMAIL`, `PHONE_IN`, `AADHAAR` (Verhoeff), `PAN`, `GSTIN` (IndicDoc base-36 + CBIC state codes), `UPI_ID` (PSP disambiguated), `IFSC`, `CARD` (Luhn):** **`100.00%` macro precision · `100.00%` macro recall · `0.00%` hard-ID false-positive rate** (0 false hits on invalid-checksum 12-digit order IDs, invalid 16-digit barcodes, corrupted GSTINs, `@router.post` Python decorators, or HSN codes).
- *Eval catch:* Added `(?<!\+)` lookbehind on `_AADHAAR_RE` after catching 1/40 `+91XXXXXXXXXX` phones accidentally passing Verhoeff checksum (raising macro recall `99.69% → 100.00%`).

### 4. Guarded Semantic Cache Threshold Curve (`120` Pairs, `45` Hard Negatives)

Source: [bench/reports/cache_eval.json](bench/reports/cache_eval.json).

| Threshold | Guarded Paraphrase Recall | Guarded Precision | Guarded False-Hit Rate ↓ | Unguarded Overall FHR | Unguarded Hard-Neg FHR |
|---:|---:|---:|---:|---:|---:|
| `0.56` *(balanced)* | **86.7%** (`39/45`) | **100.00%** | **0.00%** (`0/75`) | 58.67% (`44/75`) | 97.78% (`44/45`) |
| `0.72` *(default lock)* | **71.1%** (`32/45`) | **100.00%** | **0.00%** (`0/75`) | 49.33% (`37/75`) | **82.22%** (`37/45`) |
| `0.80` *(strict)* | 53.3% (`24/45`) | 100.00% | 0.00% (`0/75`) | 29.33% (`22/75`) | 48.89% (`22/45`) |

*(Also supports opt-in `CachePolicy.allow_cross_lingual=True`, default `False` for response-language safety; adding missing Marathi concepts `इनव्हॉइस`, `डाउनलोड`, `पीडीएफ`, and fixing `मोजणी` lifted guarded recall at `0.72` from `68.9% → 71.1%` at `0.00%` FHR.)*

![Guarded Semantic Cache Threshold Trade-Off Curve](docs/assets/cache_threshold_curve.png)

### 5. Kubernetes HPA Autoscaling: CPU vs In-Flight Requests *(Calibrated Simulation)*

Source: [bench/reports/autoscaling_experiment.json](bench/reports/autoscaling_experiment.json) · Helm manifest: [deploy/helm/sentinel/templates/hpa.yaml](deploy/helm/sentinel/templates/hpa.yaml). Ramp: `25 → 180 → 25 rps`, `900 ms` IO-bound SSE streams, `3` repeats.

| HPA Metric | High-Load Mean p95 ↓ | Max Replicas | Avg Replicas | Rejected `429`s (`%`) ↓ | Time to Stabilize |
|---|---:|---:|---:|---:|---:|
| **CPU `60%` target** | 1,539.26 ms | 2 *(stuck!)* | 2.00 | 11,855 (`39.81%`) | 127 s |
| **In-Flight `22 req/pod`** | **982.08 ms (`-36.2%`)** | **8** | 5.91 | **75 (`0.25%`)** | **0 s** |

![Kubernetes HPA Comparison Chart](docs/assets/hpa_autoscaling.png)

### 6. Pre-Registered A/B Experiments (`X1–X3`) & 4-App Dogfood Reconciliation

Source: [experiments/reports/ab_experiments.json](experiments/reports/ab_experiments.json) · [bench/reports/dogfood_report.json](bench/reports/dogfood_report.json).

| Experiment | N | SRM χ² (`p-value`, α=0.001) | Primary Effect (`95%` Bootstrap CI, 2k resamples) | Verdict |
|---|---:|---:|---|---|
| **X1:** `mock-smart` vs `mock-fast` | 240 | `2.8167` (`p=0.0933`) ✅ | Cost **`-94.1%`** (`p=0.0`) · median latency `-55.2%` (`29.0 → 13.0 ms`) | Use validator-gated cascade *(see IndicDoc offline F1)* |
| **X2:** Cache threshold `0.80` vs `0.56` | 240 | `0.2667` (`p=0.6056`) ✅ | Hit rate **`+11.74 pp`** (`[+0.92, +23.03]`, `p=0.037`) · `0.00%` FHR | Ship guarded threshold (`0.56–0.72`) |
| **X3:** Injection `flag` vs `block` | 326 | `1.2270` (`p=0.2680`) ✅ | ASR **`-91.30 pp`** (`p=0.0`) · **`0.00%`** benign FPR on both arms (`0/58`, `0/64`) | Default `block` for strict tenants |

- **Authentic Dogfood Replay (`40` requests across *IndicDoc*, *CI Doctor*, *Mnemo*, *Bahi*):** Loads real distinct records from sibling Desktop repos (`ai project 1` `benchmark_100.json`, `ai project 2` `locomo10.json`, `ai project 3` `test.jsonl`, with CI fallback): **`8` cache hits** (**`27.1%` spend saved**: `\$0.001967` saved vs `\$0.005297` billed), `3` injections blocked, `4` PII-bearing requests redacted & bypassed from cache, **`0` raw PII tokens in `sentinel.requests.v1.jsonl`**, and real Apache Parquet written via `pyarrow` (`data/parquet/sentinel_requests_v1.parquet`, `40 × 26`, `12,080 B`).
- **Prometheus vs Spark `agg_minute` Reconciliation:** **`matched = true`** (`40 == 40` requests, `2,483` tokens in, `1,903` tokens out, `0` unexplained loss, `\$0.00000000` cost & savings delta). **Provider cost reconciliation:** **`100.0%` accuracy** (`29` billed upstream requests).
- **Automated Quality, CLI & Live UI Proof:** **`72/72` `pytest` passed (`86%` coverage, `20` files at `100%`)** (incl. real `fakeredis`+`lupa` Redis Lua VM execution, real `rapidocr-onnxruntime` white-on-white PNG OCR, `X-Session-Id` cross-request crescendo, non-streaming & **streaming SSE** `L5b` HMAC `X-Tool-Approval`, multimodal cache bypass, `/v1/embeddings` budget cap, `pyarrow` Parquet, and live `helm lint` + `kubectl kustomize`), **`helm v4.3.3`** (`0` errors, `412`/`459` rendered lines), **`kubectl v1.37.3 / Kustomize v5.8.1`** (`0` errors across all 3 overlays), **`k6 v2.4.0`** (`2,442` calls, `0` errors, both exit `0`), `ruff`: `0` issues, `mypy`: `0` issues (`57` files), `pip-audit`: **`0` known CVEs**, and live headless browser QA across both `1280×800` and **`713×590`** narrow viewports (`0` JS console errors).

---

## Run in 5 Minutes (Zero API Keys Required)

```bash
# 1. Create virtualenv & install editable package + dev tools
py -3.14 -m venv .venv          # or: python3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Verify lint, types, migrations, tests, and secret scan
.\.venv\Scripts\ruff.exe check src tests redteam bench experiments analytics integrations
.\.venv\Scripts\mypy.exe src/sentinel
.\.venv\Scripts\pytest.exe -v

# 3. Start Sentinel Gateway + interactive 5-min Playground & Dashboard
.\.venv\Scripts\python.exe -m uvicorn sentinel.api.app:app --port 8080
# Open http://localhost:8080/dashboard  (Swagger docs at /docs, Prometheus at /metrics)
```

### Drop-In OpenAI Python SDK Usage

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="sk-snt-demo-local-dev-key-00000001",
)
resp = client.chat.completions.create(
    model="fast",  # aliases: fast | smart | private
    messages=[{"role": "user", "content": "Explain GST input tax credit briefly."}],
)
print(resp.choices[0].message.content)
```

### Full Docker Compose & Local Kubernetes (`kind` + Helm)

```bash
make up        # Sentinel + Mock + Redis + Postgres + Redpanda (Kafka) + Prometheus
make kind-up   # 3-node kind cluster + Helm v3 deployment (values-local.yaml)
make teardown  # Clean up Compose & kind clusters
```

### Re-Run Evaluations, Benchmarks & Dogfooding

```bash
make eval-pii           # 320 Indian PII + 120 hard benign IDs
make eval-cache         # 120 paraphrase / hard-negative threshold curve
make redteam            # 204 attacks (11 categories) + 122 benign CI ratchet gate
make redteam-fail-demo  # Reproduce exit-1 CI gate failure on weakened guard
make experiments        # Pre-registered X1, X2, X3 (SRM + bootstrap CIs)
make dogfood            # Replay IndicDoc, CI Doctor, Mnemo & Bahi + Spark reconcile
make bench              # Live HTTP open-loop S0–S10 benchmark (5 repeats)
make autoscale-exp      # CPU vs in-flight HPA discrete-event experiment
make charts             # Regenerate all 5 PNG charts in docs/assets/
```

---

## JD Skills Coverage

| JD Skill | Implementation in Sentinel |
|---|---|
| Python, FastAPI async, REST, SSE streaming | Pure ASGI middleware, OpenAI-compatible proxy (`src/sentinel/api/`) |
| LLM providers, AWS Bedrock, vLLM, routing | `BedrockConverseProvider`, `OpenAICompatProvider`, `MockProvider`, fallback, hedged requests (`src/sentinel/providers/`, `src/sentinel/routing/`) |
| Embeddings & vector search | Multilingual CPU embedder (`sentence-transformers` optional) + vectorized cosine ANN (`src/sentinel/cache/`) |
| Guardrails, prompt-injection, PII, AI safety | Checksum Indian PII, streaming unredaction, L1–L5b injection + RapidOCR multimodal + crescendo + metaphor + 204-attack red-team suite (`src/sentinel/guard/`, `redteam/`) |
| Evaluation, A/B testing, statistics | Sticky SHA-256 assignment, power sizing, chi-square SRM, 2,000-resample bootstrap CIs (`experiments/`) |
| Kafka, Spark Structured Streaming | `sentinel.requests.v1` bounded producer, 10m watermark + dedupe + idempotent Postgres/Parquet sinks (`src/sentinel/events/`, `analytics/spark/`) |
| Kubernetes, autoscaling, Docker, Helm | Multi-stage non-root read-only Dockerfile, Helm v3, Kustomize, `kind`, CPU & in-flight HPA, KEDA (`deploy/`) |
| CI/CD, GitHub Actions, security scanning | `pr.yml`, `security-gate.yml` (ratchet + `pip-audit` + Trivy), `nightly.yml`, `release.yml` (`.github/workflows/`) |
| Observability & FinOps | Prometheus metrics, per-stage spans, OTLP/Langfuse tracer, effective-dated pricing, dashboards (`src/sentinel/obs/`, `src/sentinel/accounting/`) |
| Redis, caching, rate limiting | Atomic Lua dual token-bucket (`token_bucket.lua`) & micro-USD reservations (`budget.lua`) (`src/sentinel/limits/`) |
| SQL & analytics | Postgres/SQLite Alembic schema + aggregate tables + Power BI analyst views (`alembic/`, `analytics/sql/`) |
| Reliability engineering | Triple timeouts, circuit breakers, backpressure semaphores, `preStop` drain & graceful shutdown |

---

## Documentation & Key Files

- [DESIGN.md](DESIGN.md) — Request lifecycle, fail-open/closed matrix, ASGI/Lua/streaming architecture, 100× scaling plan
- [SECURITY.md](SECURITY.md) — 10-row gateway threat model (each row backed by an automated test) & honest residual bypass list
- [COSTS.md](COSTS.md) — Compute/cost budget (`\$0.00` actual spend), pilot cost formula, effective-dated model price catalog
- [docs/RESULTS.md](docs/RESULTS.md) — Consolidated tables covering every benchmark, guardrail ablation, cache sweep & experiment
- [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md) — 14 system-design deep-dive answers with measured evidence
- [docs/LAUNCH_KIT.md](docs/LAUNCH_KIT.md) — Resume bullets, 60-second pitch, 3-minute Loom script, LinkedIn post & evidence checklist
- [CHANGELOG.md](CHANGELOG.md) — `v0.1.0` (MVP) → `v1.0.0` release notes & real eval-driven fixes
- [integrations/](integrations/) — Zero-code `.env` configs pointing *IndicDoc*, *CI Doctor*, and *Mnemo* at Sentinel

---

## Honest Limitations

1. **Single-host mock benchmark hardware:** Both `S0–S10` and `k6 v2.4.0` ran locally on a 4-core Windows laptop (`7.88 GB` RAM, Windows timer quantum `15.625 ms`) with load generator, gateway, and mock sharing localhost CPU. Absolute multi-node cloud latencies will differ; `.github/workflows/k8s-and-bench.yml` executes isolated Linux `k6` runs on `ubuntu-latest`.
2. **Docker daemon / live `kind` cluster:** `helm v4.3.3` (`helm lint` + `helm template`), `kubectl v1.37.3 / Kustomize v5.8.1` (`kubectl kustomize`), and **`k6 v2.4.0`** were all executed live locally (`0` errors). Because Docker Desktop requires admin privileges, WSL2/Hyper-V VM overhead, and reboot on an 8 GB RAM host, the HPA scaling comparison (`autoscaling_experiment.json`) uses a calibrated discrete-event HPA v2 simulator locally, while `.github/workflows/k8s-and-bench.yml` automates full live **3-node `kind`** cluster deploy & HPA verification on GitHub Actions.
3. **Synthetic / replayed traffic:** Red-team (`204` attacks + `122` benign), PII, cache, A/B experiments, and dogfooding use synthetic or replayed sibling-project cases, not live external customer traffic.
4. **No filter is 100% immune:** Sentinel now defends against **multimodal image/white-on-white OCR** (`rapidocr-onnxruntime`), **multi-turn split & crescendo escalation** (in-request + privacy-safe `X-Session-Id` tracker), **abstract allegorical metaphors**, **optional ONNX cross-encoder** models (`SENTINEL_INJECTION_ONNX_MODEL_PATH`), and **destructive tool execution** (`L5b` HMAC `X-Tool-Approval` `409` gate). Even so, `0.00%` ASR applies specifically to our 204-attack synthetic corpus; zero-shot novel adversarial attacks should always be paired with least-privilege permissions and human approval.
5. **Single-region & optional Kafka/Spark:** Multi-region active-active failover and shared Redis HNSW/Qdrant clustering are documented in [DESIGN.md](DESIGN.md) §4 rather than provisioned live.

## Licences & Third-Party Dependencies

Sentinel is released under the **MIT License** ([LICENSE](LICENSE)). All synthetic red-team attacks, benign controls, Indian PII samples, and cache prompt pairs were authored specifically for this repository under MIT. Key runtime libraries: `fastapi` (MIT), `uvicorn` (BSD-3), `pydantic` (MIT), `sqlalchemy` (MIT), `httpx` (BSD-3), `scikit-learn` (BSD-3), `scipy` (BSD-3), `numpy` (BSD-3), `prometheus-client` (Apache-2.0), `redis-py` (MIT), `openai` (Apache-2.0), `pyspark` (Apache-2.0, optional).
