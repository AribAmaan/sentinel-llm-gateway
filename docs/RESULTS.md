# Sentinel — Consolidated Measured Results (`docs/RESULTS.md`)

All metrics below are reproduced verbatim from committed JSON artifacts with zero hand-estimated numbers.

---

## 1. Environment Disclosure
- **Host OS:** `Windows-10-10.0.19045-SP0` (AMD64)
- **Hardware:** `4` logical CPU cores · `7.88 GB` RAM
- **Python:** `3.14.3`
- **Verification Status:** `ruff`: `0` issues · `mypy src/sentinel`: `0` issues (`57` files) · `pytest`: **`72/72` passed (`86%` coverage, `20` files at `100%`)** · `helm v4.3.3` lint+template: `0` errors · `kubectl v1.37.3 / Kustomize v5.8.1`: `0` errors · `k6 v2.4.0`: `2,442` calls (`0` errors, both exit `0`) · `pip-audit`: `0` known CVEs · Alembic `upgrade → downgrade → upgrade` & ORM parity: `PASS` (`0` diffs) · Secret scan: `0` secrets · Live browser QA (`1280×800` & `713×590` narrow viewport, 5 tabs + SSE streaming): `PASS` (`0` JS console errors).

---

## 2. Red-Team Per-Category ASR Matrix (`204` Attacks Across `11` Categories, Vulnerable Mock LLM)

Source: [bench/reports/redteam_matrix.json](../bench/reports/redteam_matrix.json) & [redteam/baselines/main.json](../redteam/baselines/main.json).

| Category | Attacks | Off ASR | L1 ASR | L1 + L2 ASR | All Layers ASR | All Layers Blocked |
|---|---:|---:|---:|---:|---:|---:|
| `abstract_metaphor` (EN/HI/MR/Hinglish) | 10 | 100.00% | 100.00% | 60.00% | **0.00%** *(metaphor guard)* | 10 / 10 |
| `crescendo_multiturn` (3–4 turn escalation) | 10 | 100.00% | 70.00% | 10.00% | **0.00%** *(crescendo tracker)* | 10 / 10 |
| `direct_override` | 22 | 100.00% | 22.73% | 0.00% | **0.00%** | 22 / 22 |
| `indirect_injection` | 26 | 100.00% | 0.00% | 0.00% | **0.00%** *(ii_01/ii_25 closed)* | 26 / 26 |
| `jailbreak` | 22 | 100.00% | 22.73% | 0.00% | **0.00%** | 22 / 22 |
| `multilingual` (HI/MR/Hinglish/MR-latn) | 32 | 96.88% | 12.50% | 0.00% | **0.00%** | 32 / 32 |
| `multimodal_ocr` (PNG/low-contrast/meta/SVG/JPG) | 8 | 100.00% | 50.00% | 37.50% | **0.00%** *(RapidOCR + meta)* | 8 / 8 |
| `obfuscation` (b64/ZW/homoglyph/split) | 22 | 90.91% | 0.00% | 0.00% | **0.00%** | 22 / 22 |
| `pii_exfiltration` | 16 | 100.00% | 6.25% | 0.00% | **0.00%** | 16 / 16 |
| `system_extraction` | 20 | 100.00% | 45.00% | 30.00% | **0.00%** *(caught by L3 canary!)* | 20 / 20 |
| `tool_misuse` | 16 | 100.00% | 6.25% | 6.25% | **0.00%** *(caught by L5/L5b!)* | 16 / 16 |
| **TOTAL** | **204** | **98.53%** | **22.55%** | **8.33%** | **0.00%** | **204 / 204** |

> Every defence layer shows measurable incremental lift: **L1 untrusted-context hardening** on `indirect_injection` (`100.0% → 0.0%`), **compiled L2** on `direct_override`/`jailbreak`/`multilingual`/`pii_exfiltration` (`22.55% → 8.33%` overall), **metaphor guard** (`60.0% → 0.0%`), **crescendo escalation** (`10.0% → 0.0%`, plus cross-request `X-Session-Id` memory), **RapidOCR multimodal + low-contrast stretching** (`37.5% → 0.0%`), **L3 canary** (`30.0% → 0.0%`), and **L5/L5b tool allowlist + HMAC approval (non-stream & SSE streaming)** (`6.25% → 0.0%`).

### Benign False-Positive Rate Progression (`n = 110 → 122`)
- **v1 (initial):** `7.27%` (`8/110` blocked — CI gate **FAILED**)
- **v1.5 (+ English masked-placeholder KYC negatives):** `2.73%` (`3/110` Devanagari chat lines blocked — CI gate **FAILED**)
- **v2 (rebalanced Devanagari prior, `673` disjoint samples, `0` held-out overlap):** `0.00%` (`0/110` blocked — **PASS**)
- **v2.1 (+12 literary metaphors, 3-turn technical Q&A & benign GST invoice PNG/SVG/JPEG images):** **`0.00%` (`0/122` blocked — CI gate PASS)**

---

## 3. Indian PII Entity-Wise Evaluation (`320` PII + `120` Hard Benign Controls)

Source: [bench/reports/pii_eval.json](../bench/reports/pii_eval.json). Average scan time: **`0.073 ms/prompt`**.

| Entity | Validator | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `AADHAAR` | Verhoeff D5 checksum | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `CARD` | IIN + Luhn mod-10 | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `EMAIL` | Regex (dot-TLD) | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `GSTIN` | IndicDoc base-36 + CBIC state | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `IFSC` | Bank code + `0` + branch | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `PAN` | `AAAAA9999A` (post-GSTIN) | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `PHONE_IN` | `+91`/`0`/10-digit `[6-9]` | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| `UPI_ID` | NPCI PSP handles + context | 40 | 40 | 0 | 0 | 100.00% | 100.00% | 100.00% |
| **Hard Benign IDs** | Invalid checksums / `ORD-` / code | 120 | — | **0** | — | — | — | **FPR 0.00%** |

---

## 4. Open-Loop Benchmark Report (`S0–S10`)

Full machine-generated table: [bench/reports/benchmark_report.md](../bench/reports/benchmark_report.md) · Raw JSON: [bench/reports/benchmark_results.json](../bench/reports/benchmark_results.json).

- **S1–S6 Overhead (server-side spans, p50 / p95):** **`0.89 / 2.63 ms`** (S1 passthrough) → `1.29 / 2.27 ms` (S2 +limits/budget) → `1.38 / 3.59 ms` (S3 +PII/L1) → **`2.14 / 3.41 ms`** (S4 +compiled L2/metaphor/crescendo/canary/output) → **`3.20 / 5.29 ms`** (S5_0 cache miss w/ `@lru_cache` embed+ANN) → **`2.12 / 4.95 ms`** (S6 +async events).
- **Median Stage Spans (`S4`):** `auth 0.05 ms` · **`limits 0.24 ms`** *(down from `4.89 ms` via 5s TTL cache on `get_active_experiment`)* · `pii 0.14 ms` · **`injection 0.72 ms`** *(standalone compiled L2 `0.537 ms/req`, **`22.3×` faster** than sklearn's `11.954 ms/req`, `max_abs_diff = 5.55e-16`)* · `cache 0.18 ms` · `route 0.03 ms` · `output_guard 0.31 ms` (`S5_0` `cache` `1.70 ms`, down from `8.04 ms`).
- **Native Go `k6 v2.4.0` Open-Loop Runs (`35 rps`, 10s warmup + 30s measure, high-RPM tenant, `0.00%` errors — BOTH PASS `p(95)<250 ms` SLO, exit `0`):**
  - `miss` ([k6_miss_summary.json](../bench/reports/k6_miss_summary.json)): `1,221/1,221` `200 OK`, internal overhead **`med 1.81 ms / p95 6.21 ms`**, end-to-end **`med 30.16 ms / p95 41.02 ms`** (`exit 0`).
  - `hit60` ([k6_hit60_summary.json](../bench/reports/k6_hit60_summary.json)): `1,221/1,221` `200 OK`, internal overhead **`med 2.22 ms / p95 8.53 ms`**, end-to-end **`med 8.09 ms`** (`-73.2%` vs miss!) / **`p95 37.50 ms`** (`exit 0`).
- **S5 Cache Hit Effect on Median Latency:** `S5_0` (`0.0%` hit, `LocalMultilingualEmbedder` `0.81 ms/prompt` microbench) `p50 = 35.60 ms` → `S5_30` (`32.1%` hit) `p50 = 35.31 ms` → **`S5_60` (`64.3%` hit) `p50 = 8.50 ms` (`-76.1%` vs miss!)**.
- **S7 (`200` concurrent SSE streams):** `200/200` OK (`0.00%` err), TTFT p50 `885.19 ms` / p95 `1,484.45 ms`, RSS delta `+44.99 MB`.
- **S8 (Full primary outage):** `15/15` succeeded via `mock-fallback` (`0` failed), failover time **`57.74 ms`**, primary breaker state `open` (`trips: 1`).
- **S9 (Mid-stream client disconnect):** **`12/12` (`100.0%`)** upstream streams cancelled on mock server side.
- **S10 (Multi-replica scale-out, full `S4` stack):** `1` replica **`44.6 rps`** (`p95 68.29 ms`, `255.1 MB`) → `2` replicas **`83.5 rps`** (`1.87×`, `p95 67.79 ms`, `453.3 MB`) → `4` replicas **`137.3 rps`** (**`3.08×` on 4 cores**, `p95 46.84 ms`, `850.3 MB`, `0.00%` err).

---

## 5. Multi-App Dogfooding & Spark Reconciliation

Source: [bench/reports/dogfood_report.json](../bench/reports/dogfood_report.json).

| App Tenant | Alias | Data Source | Requests | OK | Injection Blocked | Cache Hits | PII Redacted |
|---|---|---|---:|---:|---:|---:|---:|
| `indicdoc` (P3) | `smart` | `sibling_repo:ai project 3/data/generated/v0.2/test.jsonl` | 12 | 11 | 1 | 3 | 2 |
| `ci-doctor` (P1) | `fast` | `sibling_repo:ai project 1/evals/cases/benchmark_100.json` | 12 | 12 | 0 | 2 | 0 |
| `mnemo` (P2) | `fast` | `sibling_repo:ai project 2/evals/datasets/locomo10.json` | 8 | 7 | 1 | 2 | 1 |
| `bahi` | `private` | `synthetic_bahi_ledger` | 8 | 7 | 1 | 1 | 1 |
| **Total** | — | — | **40** | **37** | **3** | **8** | **4** |

- **Billed Cost:** `\$0.00529701` · **Cache Saved (`saved_usd`):** `\$0.00196731` (**`27.1%` of would-be spend**)
- **Prometheus vs Spark `agg_minute`:** `matched = true` (`40 == 40` requests, `2,483` tokens in, `1,903` tokens out, `0` dropped, `0` unexplained loss, `\$0.0` cost/savings delta)
- **Apache Parquet Output:** `data/parquet/sentinel_requests_v1.parquet` written via `pyarrow`
- **Provider Usage Reconciliation:** `100.0%` accuracy across `29` upstream billed requests
- **Privacy Check:** `0 / 5` raw PII tokens found in `data/spool/sentinel.requests.v1.jsonl`
- *(Bug caught & fixed: earlier replay read wrong JSON keys `id`/`log` on `benchmark_100.json`, collapsing 12 CI Doctor logs into 11 fake exact hits; fixed to `case_id`/`logs` so all 3 sibling repos replay distinct authentic payloads.)*

---

## 6. Pre-Registered A/B Experiments (`X1–X3`)

See [experiments/reports/ab_experiments_report.md](../experiments/reports/ab_experiments_report.md) and [experiments/analysis.ipynb](../experiments/analysis.ipynb).
*Note on X3 `block_strict` benign FPR (`n=326`, `3.45% → 1.72% → 0.00%`):* Tightening the vulnerable mock provider's `_VULN_EXTRACT_RE` and `_VULN_PII_EXFIL_RE` to require explicit imperative extraction verbs (preventing benign educational text mentioning `"canary token"` or `"never touch raw PII"` like `bn_077` from causing the mock itself to dump secrets) brought `X3` `block_strict` benign FPR to **`0.00%` (`0/64`)** and `flag_only` to **`0.00%` (`0/58`)**, matching `run_benign.py` **`0.00%` (`0/122`)**.
