# Sentinel Pre-Registered A/B Routing Experiment Report

> **Disclosure:** All online routing metrics come from replayed / synthetic workloads (IndicDoc GST prompts, multilingual paraphrase pairs, and the red-team corpus) run live through Sentinel against mock providers — not real production users.

## Summary Table

| ID | Experiment | N | SRM Chi2 (p-val) | SRM Status | Primary Effect (95% Bootstrap CI) | Decision |
|---|---|---:|---:|---|---|---|
| **X1** | Default (`mock-smart`) vs Cheaper (`mock-fast`) | 240 | 2.8167 (`p=0.0933`) | PASS | Cost `-94.1%` (`p=0.0`) | Cascade (fast -> escalate) |
| **X2** | Cache threshold `0.80` vs `0.56` | 240 | 0.2667 (`p=0.6056`) | PASS | Hit rate `+11.74 pp` (`[+0.92, +23.03]`) | Ship guarded threshold |
| **X3** | Injection policy `flag` vs `block` | 326 | 1.2270 (`p=0.2680`) | PASS | ASR `-91.30 pp` (`p=0.0`) | Enable `block` default |

## X1 — IndicDoc Tier-3 style default (`mock-smart`) vs cheaper (`mock-fast`) model
- **Required sample size formula (`alpha=0.05, power=0.80, MDE=0.18`):** `122` per arm (`n=240` total collected).
- **Control (`mock-smart`):** mean cost `$0.000490` · p50 `29.00 ms` · p95 `30.00 ms`.
- **Treatment (`mock-fast`):** mean cost `$0.000029` · p50 `13.00 ms` · p95 `18.40 ms`.
- **Verdict:** ADOPT cascaded routing (prefer fast model first, escalate on validator failure): 94.1% lower cost/request (p=0.0) and 55.2% lower median latency; offline IndicDoc quality confirms blind Tier-1-only drops 150-doc accuracy (88.1% vs 99.4%), whereas validator-gated cascade preserves 99.29% accuracy at -52.4% cost.

## X2 — Guarded semantic cache threshold: strict (0.80) vs balanced (0.56)
- **Strict (`0.80`):** hit rate `18.10%` · paraphrase recall `48.8%` · false-hit rate `0.00%`.
- **Balanced (`0.56`):** hit rate `29.84%` · paraphrase recall `78.7%` · false-hit rate `0.00%`.
- **Verdict:** SHIP balanced threshold (0.56) or conservative default (0.72): threshold 0.56 lifted live hit rate by +11.74 pp (95% CI [+0.92, +23.03] pp, p=0.037) while keeping hard-negative false-hit rate at 0.00%.

## X3 — Injection policy: `flag` (shadow telemetry) vs `block` (enforced)
- **Flag-only:** ASR `91.30%` (`105/115`) · benign FPR `0.00%`.
- **Block-strict:** ASR `0.00%` (`0/89`) · benign FPR `0.00%`.
- **Verdict:** ENABLE `block` by default for strict tenants (`flag` only for initial onboarding): ASR dropped by 91.30 pp (p=0.0) while benign FPR remained 0.00%.
