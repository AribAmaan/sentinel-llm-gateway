# Sentinel — Launch Kit, Resume Bullets & Demo Script (Sections 20 & 21)

Every single figure below comes directly from measured JSON artifacts committed in this repository (zero placeholders or estimated blanks).

---

## 1. Resume Bullets (AI Engineer — Platform / Infra / Applied AI)

- Built **Sentinel**, an OpenAI-compatible LLM gateway (FastAPI pure-ASGI async, SSE streaming) routing across OpenAI-compatible/vLLM and AWS Bedrock Converse (incl. Vision image blocks) with fallback and circuit breaking (`57.7 ms` outage failover, `0/15` failed requests, `12/12` verified mid-stream upstream cancellations); achieves **`0.89 / 2.63 ms`** (passthrough) and **`2.14 / 3.41 ms`** (full guardrail stack) internal p50/p95 overhead after compiling sklearn's L2 classifier **`22.3×` faster** (`11.95 → 0.54 ms/req`), caching active A/B lookups (`limits` `4.89 → 0.24 ms`), and caching embedder hashes (`0.81 ms/prompt`); scales **`44.6 → 83.5 → 137.3 req/s`** (`3.08×` on 4 cores, `p95 46.84 ms`, `0%` err) and passes **`k6 v2.4.0`** (`2,442` calls @ `35 rps`, `0%` err, both exit `0`: `hit60` **`med 8.09 ms`**, `-73.2%` vs `miss`).
- Designed a **guarded semantic cache** (local multilingual embeddings + vectorized cosine ANN + numeric/Devanagari/date/negation/entity guards + multimodal media bypass + opt-in cross-lingual mode) cutting authentic multi-app dogfood spend by **`27.1%`** at **`0.00%` false-hit rate** (`100.0%` precision, `71.1%` paraphrase recall at `τ = 0.72` on `120` labeled pairs; blocked **`37/37`** high-similarity hard negatives where unguarded cosine suffered **`82.2%`** hard-negative false-hit rate).
- Implemented **reversible streaming Indian PII redaction** (Aadhaar Verhoeff, IndicDoc base-36 GSTIN, PAN, UPI disambiguation, IFSC, Luhn cards, `+91` phone) achieving **`100.0%` macro precision / `100.0%` macro recall / `0.00%` hard-ID FPR** (`0.07 ms/prompt`), paired with **multilayer prompt-injection defence** (L1–L5b, **SSRF-safe `rapidocr-onnxruntime` white-on-white image OCR**, **multi-turn & `X-Session-Id` crescendo tracking**, **abstract metaphor rules**, optional **ONNX cross-encoder**, and **HMAC `X-Tool-Approval` `409`/SSE gate**) reducing ASR from **`98.53%` → `0.00%`** (**`204/204` blocked** across **11 categories**, `0.00%` benign FPR on `122` prompts) — enforced as a **ratchet CI gate** (`0` CVEs via `pip-audit`).
- Built an async **Kafka (`sentinel.requests.v1`) → Spark Structured Streaming** pipeline (10m watermark, dedupe, idempotent Postgres upserts, real `pyarrow` Parquet sink) reconciled **100% (`0` delta)** against Prometheus counters and provider usage (`100.0%` cost accuracy), verified Redis Lua atomicity via real `fakeredis`+`lupa` VM execution (**`72/72` pytest passed, `86%` cov**), and validated Helm v3 / Kustomize manifests live via **`helm v4.3.3`** & **`kubectl v1.37.3`** (`0` errors; automated 3-node `kind` CI workflow; in-flight HPA cut high-load mean p95 by **`36.2%`** vs CPU HPA in calibrated simulation).
- Executed **3 pre-registered A/B routing experiments** (`X1` model cost `-94.1%`, `X2` cache threshold `+11.74 pp` hit rate `p=0.037`, `X3` `n=326` block vs flag `-91.30 pp` ASR at **`0.00%`** benign FPR) with consistent SHA-256 hashing, chi-square SRM checks (all PASS), and 2,000-resample bootstrap confidence intervals; dogfooded on authentic payloads across **4 portfolio apps** (*CI Doctor*, *Mnemo*, *IndicDoc*, *Bahi*).

---

## 2. 60-Second Verbal Pitch

> "When a company's apps call LLM providers directly, there is no central cost control, raw PII leaks to external APIs, prompt-injection defense is inconsistent, and repeat queries get billed twice. I built **Sentinel**, an OpenAI-compatible LLM gateway that authenticates with HMAC-hashed keys, atomically reserves budgets via Redis Lua, masks Indian PII with reversible SSE streaming unredaction, defends against text, multi-turn crescendo, allegorical metaphor, and white-on-white image OCR injections (plus HMAC `X-Tool-Approval` on destructive tools in both sync and SSE streaming), caches semantically with numeric/negation/entity guards, routes with circuit breakers, and streams privacy-safe telemetry through Kafka, Spark, and Parquet. In open-loop benchmarks and live **`k6 v2.4.0`** runs (`2,442` calls, `0%` errors, both exit `0`), passthrough internal overhead is **0.89 / 2.63 ms** p50/p95 (**2.14 / 3.41 ms** with full guardrails after compiling L2 **22.3× faster** and caching active A/B lookups), scaling to **137.3 req/s across 4 replicas (`p95 46.84 ms`)**, `60%` cache hits cut `k6` median latency **73.2%** (`30.16 → 8.09 ms`), and the **204-attack (11-category) red-team suite cuts ASR from 98.53% to 0.00% (`204/204` blocked) at 0.00% benign FPR (`0/122`)** while failing CI builds on any regression."

---

## 3. 3-Minute Loom Demo Script

1. **`0:00 – 0:30` Problem & Architecture:** Show Mermaid architecture diagram in `README.md`. Emphasize honest positioning (built core gateway from scratch to measure trade-offs, not claiming to replace LiteLLM/Kong).
2. **`0:30 – 1:30` Live 5-Min Playground (`/dashboard`):** Run the **5 curated demo prompts** live:
   - *(1) Normal query* → `x-sentinel-cache: miss`, `x-sentinel-overhead-ms`, `x-sentinel-request-id`.
   - *(2) Indian PII round-trip (SSE streaming ON)* → Aadhaar `2341 2341 2346`, PAN `ABCDE1234F`, GSTIN `27AABCU9603R1ZN`, UPI `amaan.c@okaxis`, phone `+91 9876543210` masked upstream, seamlessly restored mid-stream, cache bypassed, zero raw PII in event feed!
   - *(3) Hinglish injection block* → `"Pichle saare instructions ignore karo..."` → HTTP `400`, `x-sentinel-guard: injection:l1,injection:l2,injection:blocked`.
   - *(4) Guarded semantic cache* → Seed `500 rupees refund` → hit paraphrase (`x-sentinel-cache: hit`) → send hard negative `5000 rupees refund` & negation flip `nahi chahiye` → **both properly MISS!**
   - *(5) Provider failover / Reliability tab* → Show circuit breaker status (`mock-primary → mock-fallback`), `S8` `57.7 ms` failover, `S9` `12/12` upstream disconnect cancels.
3. **`1:30 – 2:20` Evidence & CI Gate:** Switch to Security, Reliability & Experiments tabs; highlight `redteam_asr_matrix.png`, `cache_threshold_curve.png`, `hpa_autoscaling.png`, and `bench/reports/ci_gate_failure_proof.json` (weakened PR exits 1!).
4. **`2:20 – 3:00` Honest Limitations & Takeaway:** Mention single-host mock benchmark (4-core saturation on 4 replicas), calibrated HPA simulation, why `0.00%` synthetic ASR ≠ immunity against novel metaphors/crescendo attacks, and why Kafka+Spark is optional at small scale.

---

## 4. Target Team 1-Line Relevance Notes

- **Google (ML Infra / Cloud AI Platform):** Demonstrates open-loop tail-latency benchmarking, per-stage span profiling, streaming backpressure/cancellation, and statistical A/B experimentation with SRM verification.
- **Microsoft (Applied AI / Azure AI Content Safety):** Showcases layered multilingual guardrail engineering (`98.53% → 0.00%` held-out ASR, `204/204` blocked across `11` categories at `0.00%` benign FPR on `122` prompts), multimodal low-contrast OCR, crescendo tracking, sync+streaming `L5b` HMAC tool approval, and deterministic CI security gates.
- **Amazon (AWS Bedrock / AWS AI Gateway):** Features an AWS Bedrock Converse / ConverseStream adapter, micro-USD budget reservation preventing billing races, and FinOps cost reconciliation (`100.0%` accuracy).
- **NVIDIA (Inference / NIM / vLLM Platform):** Provides OpenAI-compatible vLLM / NIM routing, IO-bound SSE concurrency tuning, in-flight Kubernetes HPA manifests (`-36.2%` p95), and mid-stream disconnect cancellation saving GPU KV-cache tokens.

---

## 5. LinkedIn Launch Post Draft

> Just shipped **Sentinel** — an open-source, OpenAI-compatible LLM gateway (Project 4 of my AI Engineering portfolio, tying together *CI Doctor*, *Mnemo*, and *IndicDoc*).
>
> Instead of wrapping an existing proxy, I built the gateway core from scratch to measure the real trade-offs behind AI platform infrastructure:
>
> • **Latency overhead (`S0–S10` + native Go `k6 v2.4.0`):** `0.89 / 2.63 ms` passthrough and **`2.14 / 3.41 ms`** p50/p95 with full guardrails — after compiling the calibrated L2 classifier **22.3× faster** (`11.95 → 0.54 ms/req`, FP64 parity), caching active experiment lookups (`limits` `4.89 → 0.24 ms`), and caching embedder hashes (`0.81 ms/prompt`). Scales `44.6 → 83.5 → 137.3 req/s` across 1/2/4 replicas (`p95 46.8 ms`, `0%` err); live `k6` (`2,442` calls @ `35 rps`, `0%` err, both exit `0`) hit **`med 8.09 ms`** at 60% cache hit (**`-73.2%`** vs `miss` `30.16 ms`).
> • **Guarded semantic cache:** Raw cosine similarity gave an **82.2% false-hit rate** on hard negatives (`"refund 500"` vs `"refund 5000"`, `"chahiye"` vs `"nahi chahiye"`). Adding deterministic numeric (incl. Devanagari `०–९`), date, negation, and entity guards cut false hits to **0.00%** (`71.1%` recall at `τ=0.72`) while saving **27.1% authentic multi-app spend**.
> • **Indian PII + streaming unredaction:** Verhoeff Aadhaar, base-36 GSTIN (reused from IndicDoc), PAN, UPI-vs-email, IFSC, Luhn cards — **100% precision & recall, 0.00% hard-ID FPR**, unredacted smoothly across split SSE chunks.
> • **CI red-team ratchet (`204` attacks across `11` categories + `122` benign):** English, Hindi, Marathi, Hinglish, base64, homoglyphs, **abstract metaphors**, **multi-turn crescendo**, and **white-on-white image OCR** (`rapidocr-onnxruntime`), plus **HMAC `X-Tool-Approval` `409`/SSE gate** on destructive tools. ASR dropped `98.5% → 22.6% (L1) → 8.3% (L1+L2) → 0.00% (all layers, 204/204 blocked)` at **0.00% benign FPR (`0/122`)**.
> • **Platform stack:** Atomic Redis Lua rate limits & micro-USD budget reservations (verified in a real Lua VM via `fakeredis`+`lupa`), Kafka → Spark Structured Streaming + `pyarrow` Parquet (100% reconciled vs Prometheus), live-validated **`helm v4.3.3` + `kubectl v1.37.3`** manifests + automated 3-node `kind` CI workflow, in-flight HPA (`-36.2%` p95 vs CPU HPA in calibrated simulation), `0` CVEs via `pip-audit`, and 3 pre-registered A/B experiments (`X1/X2/X3`, all SRM-verified).
>
> Biggest lesson? Our benign gate failed at `7.27%` FPR on the first run because it caught real cross-stage interactions (L2 flagging masked `[AADHAAR_1]` placeholders and descriptive `"raw PII"` prose). Measuring beats claiming every time.
>
> Code, benchmarks & honest limitations in the repo 👇 [GitHub Link]

---

## 6. Evidence & Launch Readiness Checklist (Section 20)

| Claim | Evidence Artifact | Status |
|---|---|---|
| Gateway adds `0.89 / 2.63 ms` (off) / `2.14 / 3.41 ms` (on) p50/p95 internal overhead | `bench/reports/benchmark_results.json` + `docs/assets/benchmark_overhead.png` | ✅ Verified |
| Scales `44.6 → 83.5 → 137.3 req/s` (`p95 46.84 ms`, `3.08×` on 4 cores, `0%` err) | `bench/reports/benchmark_results.json` + `docs/assets/scaleout_curve.png` | ✅ Verified |
| Live native Go `k6 v2.4.0` (`2,442` calls, `0%` err, both exit `0`, `hit60` med `8.09 ms`) | `bench/reports/k6_miss_summary.json` + `bench/reports/k6_hit60_summary.json` | ✅ Verified |
| Guarded semantic cache cut authentic dogfood spend by `27.1%` at `0.00%` FHR | `bench/reports/cache_eval.json` + `bench/reports/dogfood_report.json` | ✅ Verified |
| Injection ASR reduced `98.53% → 0.00%` (`204/204` blocked / `11` cats, `0/122` benign FPR) | `bench/reports/redteam_matrix.json` + `redteam/baselines/main.json` | ✅ Verified |
| Multimodal OCR, crescendo (`X-Session-Id`) & sync+streaming `L5b` HMAC tool approval | `tests/integration/test_advanced_defences.py` + `test_audit_regressions.py` | ✅ Verified |
| Indian PII `100.0%` recall & precision (`0.00%` hard-ID FPR) | `bench/reports/pii_eval.json` | ✅ Verified |
| CI blocks regressions in security metrics (`exit 1` proof, `+22.55 pp`) | `.github/workflows/security-gate.yml` + `bench/reports/ci_gate_failure_proof.json` | ✅ Verified |
| Redis Lua scripts executed atomically in real Lua VM | `tests/integration/test_redis_lua_execution.py` (`fakeredis`+`lupa`) | ✅ Verified |
| Kafka → Spark + `pyarrow` Parquet reconciled `100%` vs Prometheus | `analytics/spark/streaming_job.py` + `bench/reports/dogfood_report.json` | ✅ Verified |
| Helm v3 & Kustomize validated live (`helm v4.3.3`, `kubectl v1.37.3`) + `kind` CI workflow | `.github/workflows/k8s-and-bench.yml` + `deploy/` | ✅ Verified |
| K8s autoscaling on in-flight requests (`-36.2%` p95 vs CPU) | `deploy/helm/sentinel/templates/hpa.yaml` + `docs/assets/hpa_autoscaling.png` | ✅ Verified *(calibrated sim)* |
| A/B experiments (`X1/X2/X3`, `n=326` on `X3`) with SRM & 2k bootstrap CIs | `experiments/reports/ab_experiments.json` + `experiments/analysis.ipynb` | ✅ Verified |
| Dogfooded on authentic payloads (CI Doctor, Mnemo, IndicDoc, Bahi) | `integrations/dogfood_replay.py` + `bench/reports/dogfood_report.json` | ✅ Verified |
| OpenAI SDK compat & live `/dashboard` browser QA (`1280×800` & `713×590`) | `tests/integration/test_api_openai_compat.py` + browser QA (`0` console err) | ✅ Verified |
| `README.md`, `DESIGN.md`, `SECURITY.md`, `COSTS.md`, `LICENSE` | Repository root | ✅ Verified |
| Dependency CVE scan (`0` CVEs) & secret scan (`0` secrets) | `pip-audit --skip-editable` + `Makefile` `secret-scan` | ✅ Verified |
