# Sentinel — Compute & Cost Budget (`COSTS.md`)

**Philosophy:** Local-first, zero-API-cost reproducibility. All CI gates, red-team runs, cache evaluations, A/B plumbing runs, and S0–S10 load benchmarks execute against the deterministic mock LLM provider (`$0.00` cloud spend). Real cloud APIs (OpenAI, NVIDIA NIM, AWS Bedrock) are strictly optional and protected by Sentinel's own atomic micro-USD budget reservations.

---

## 1. Local & Cloud Line-Item Plan

| Line Item | Plan | Actual Spend (This Repo) | Safeguards |
|---|---|---:|---|
| **Local dev & CI stack** | SQLite WAL + in-process async limiter/cache (or Docker Compose w/ Redis, Postgres, Redpanda, Spark) | **\$0.00** | Runs comfortably on 8 GB RAM (`SENTINEL_KAFKA_ENABLED=false` locally; run Spark & `kind` separately when RAM < 16 GB) |
| **Load & benchmark suite (S0–S10)** | Standalone HTTP `sentinel-mock` subprocess | **\$0.00** | Never run open-loop load tests against paid provider APIs |
| **Red-team suite (204 attacks + 122 benign)** | Deterministic `--mode vulnerable-mock` (+ local `rapidocr-onnxruntime` OCR) | **\$0.00** | Weekly optional live sample capped at ≤ 20 calls |
| **Embeddings (`LocalMultilingualEmbedder`)** | Local 384-d CPU embedder (optional `paraphrase-multilingual-MiniLM-L12-v2`) | **\$0.00** | Zero external embedding API spend |
| **L2 Injection Classifier** | Local compiled `scikit-learn` TF-IDF + Calibrated LR (`246.8 KB` joblib, `0.54 ms/req`) | **\$0.00** | Trained on CPU in < 3 seconds; compiled into pure-Python sparse lookup |
| **Real LLM APIs (Optional)** | Dogfooding / weekly live spot check / X1 quality sample | **\$0.00** *(see note)* | Dogfood Sentinel's own `monthly_budget_usd` + `daily_budget_usd` caps + soft 80% alert + provider console hard cap |
| **AWS Bedrock (Optional)** | Single region (`us-east-1`), tiny smoke run | **\$0.00** | AWS Budgets alarm at 50% / 80% / 100% |
| **vLLM GPU Pod (Optional)** | Skipped without GPU; mock/OpenAI-compat locally | **\$0.00** | Do not rent cloud GPU unless measuring live CUDA KV-cache |
| **Managed Cloud K8s (Optional Demo)** | 1–2 day demo window on small 2-node group | **\$0.00** | `make teardown`, cost-allocation tags, calendar reminder |
| **Total Actual Cloud Spend** | — | **\$0.00** | Verified via mock-first execution |

*Note:* Offline quality reference in Experiment X1 reuses previously measured Portfolio Project 3 (*IndicDoc*) NVIDIA NIM results (`\$0.1940` total spend documented inside `ai project 3/COSTS.md`, not re-billed here).

---

## 2. API Cost Estimation Formula (For Optional Live Runs)

Before launching any paid live pilot or weekly red-team spot check, estimate cost with:

$$\text{Estimated Cost (USD)} = N_{\text{calls}} \times \left(\frac{\bar{t}_{\text{in}}}{10^6} \cdot p_{\text{in}} + \frac{\bar{t}_{\text{out}}}{10^6} \cdot p_{\text{out}}\right)$$

Run a 20-call pilot first to measure actual $\bar{t}_{\text{in}}$ and $\bar{t}_{\text{out}}$, then scale $N_{\text{calls}}$.

### Example Pilot Estimate (`20` live calls + `50` weekly red-team calls = `70` calls, avg `220` in / `120` out tokens)
- On `gpt-4o-mini` / `mock-fast` rates (`\$0.15 / \$0.60` per 1M tokens): `70 × (220×0.15 + 120×0.60) / 1e6 = \$0.00735` (< 1 cent)
- On `claude-3-5-sonnet` / frontier rates (`\$3.00 / \$15.00` per 1M tokens): `70 × (220×3.00 + 120×15.00) / 1e6 = \$0.1722`

---

## 3. Seeded Effective-Dated Model Price Catalog (`model_prices` table)

> Always check live vendor pricing pages before billing production tenants and update via `POST /admin/prices` with the exact `effective_from` date — never hardcode prices on the request path.

| Provider | Model | Input (\$/1M tok) | Output (\$/1M tok) | Effective From |
|---|---|---:|---:|---|
| `mock-primary` | `mock-fast` | 0.150000 | 0.600000 | `2026-01-01` |
| `mock-primary` | `mock-smart` | 2.500000 | 10.000000 | `2026-01-01` |
| `mock-fallback` | `mock-fast` | 0.200000 | 0.800000 | `2026-01-01` |
| `mock-fallback` | `mock-smart` | 3.000000 | 12.000000 | `2026-01-01` |
| `mock-private` | `mock-private-7b` | 0.080000 | 0.240000 | `2026-01-01` |
| `openai` | `gpt-4o-mini` | 0.150000 | 0.600000 | `2026-01-01` |
| `openai` | `gpt-4o` | 2.500000 | 10.000000 | `2026-01-01` |
| `openai` | `text-embedding-3-small` | 0.020000 | 0.000000 | `2026-01-01` |
| `bedrock` | `amazon.nova-lite-v1:0` | 0.060000 | 0.240000 | `2026-01-01` |
| `bedrock` | `anthropic.claude-3-5-haiku-20241022-v1:0` | 0.800000 | 4.000000 | `2026-01-01` |
| `bedrock` | `anthropic.claude-3-5-sonnet-20241022-v2:0` | 3.000000 | 15.000000 | `2026-01-01` |
| `nvidia` | `nvidia/nemotron-3.5-lightning-30b-a3b` | 0.200000 | 0.600000 | `2026-01-01` |
| `nvidia` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | 0.900000 | 2.700000 | `2026-01-01` |
| `vllm` | `qwen2.5-7b-instruct` | 0.050000 | 0.150000 | `2026-01-01` |

---

## 4. Cost Accounting Accuracy (Measured)

In the multi-app dogfood replay (`bench/reports/dogfood_report.json`):
- **Matched billed requests:** `29` (out of `40` total across IndicDoc, CI Doctor, Mnemo, and Bahi: `8` authentic cache hits, `3` injection blocks, `29` upstream calls)
- **Gateway computed total:** `\$0.00529701` vs provider reported total `\$0.00529701`
- **Absolute diff:** `\$0.00000000` (**`100.0%` cost accuracy**, `0` estimated-usage fallbacks on provider-reported usage)
- **Simulated cache savings (`saved_usd`):** `\$0.00196731` (**`27.1%` of total would-be spend**)
