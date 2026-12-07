# Sentinel — Threat Model & Security Policy

A security gateway must itself be hardened. Every row of this threat model is mapped to an automated verification test in `tests/` or `.github/workflows/`.

---

## 1. Threat Model of the Gateway Itself

| # | Threat | Example Attack | Mitigation Implemented | Automated Proof |
|---|---|---|---|---|
| **T1** | **Stolen API key** | Key accidentally leaked in app repo or client logs | Keys are generated via `secrets.token_urlsafe(30)`, returned **once** on creation, stored strictly as **HMAC-SHA-256** digest (`key_hash`), never plaintext. Instant revocation (`DELETE /admin/keys/{id}`) invalidates TTL cache; `last_used_at` tracked; only `key_prefix` logged. | `tests/integration/test_admin_security.py::test_threat_01_stolen_api_key_hashed_storage_and_revoke` |
| **T2** | **Cross-tenant cache leak** | Tenant A's cached answer returned to Tenant B | `tenant_id` is embedded in both `exact_hash` and `scope_key`, semantic ANN buckets are partitioned per `scope_key`, and `ExactCache.get()` double-checks `entry.tenant_id == tenant_id`. PII-bearing requests and failed output guards are never cached. | `tests/integration/test_admin_security.py::test_threat_02_cross_tenant_cache_isolation` & `tests/unit/test_cache_guards.py` |
| **T3** | **SSRF via provider base URL** | Admin config points to `http://169.254.169.254/latest/meta-data/` or `file:///etc/passwd` | `validate_provider_url()` enforces `http`/`https` only, rejects embedded credentials, bans cloud metadata IPs (`169.254.169.254`, `169.254.170.2`, `100.100.100.200`), and requires hostname membership in `SENTINEL_ALLOWED_PROVIDER_HOSTS`. No user-supplied URLs exist on the request path. | `tests/integration/test_admin_security.py::test_threat_03_ssrf_provider_base_url_allowlist` |
| **T4** | **Log / event leakage** | Raw user prompt, Aadhaar, PAN, or phone appears in Kafka topic or logs | `RequestEventV1` uses `ConfigDict(extra="forbid")` (rejecting any raw `prompt`/`response` field), stores only `prompt_hash` (SHA-256) and integer `pii_counts`. `PIITokenVault` resides strictly in request memory, omits plaintext from `__repr__`, and is wiped in `finally:`. | `tests/integration/test_admin_security.py::test_threat_04_log_and_event_spool_scrubbing` & `tests/unit/test_accounting_events.py` |
| **T5** | **Regex DoS (ReDoS)** | 100 KB pathological input triggers catastrophic backtracking in L1 heuristics or PII regex | All regexes avoid nested ambiguous quantifiers; `HeuristicScanner` bounds input slices (`max_chars=32,768` head+tail), caps base64 candidates to 8 blobs; `PIIDetector` chunks input cleanly in O(N) time. | `tests/unit/test_injection_guard.py::test_l1_redos_linear_time_fuzz` |
| **T6** | **Oversized payloads / cost blast** | Multi-MB prompt, chunked stream, spoofed small `Content-Length`, or `max_tokens=999999` causes OOM or runaway bill | Pure ASGI middleware enforces `SENTINEL_MAX_BODY_BYTES` (default `1 MiB`, HTTP `413` on `Content-Length` **and** unconditional streamed body byte counting on `POST`/`PUT`/`PATCH`); `max_tokens` clamped to `SENTINEL_MAX_TOKENS_CAP`; global & per-tenant concurrency semaphores enforce `503`/`429`. | `tests/integration/test_admin_security.py::test_threat_06_oversized_payload_rejected_413` |
| **T7** | **Header injection / spoofing** | Client fakes `x-sentinel-cache: hit`, `x-sentinel-guard: bypassed`, or `x-sentinel-request-id` | ASGI middleware unconditionally strips **all** incoming `x-sentinel-*` headers from `scope["headers"]` and assigns authoritative server-side values. | `tests/integration/test_admin_security.py::test_threat_07_header_spoofing_stripped` |
| **T8** | **Admin API exposure** | Regular tenant key or public internet caller accesses `/admin/*` | Separate `X-Admin-Key` verified with constant-time `hmac.compare_digest`; NGINX Ingress template explicitly denies `^~ /admin` (`403`); `NetworkPolicy` restricts pod ingress/egress; strict Pydantic policy validation (`extra="forbid"`). | `tests/integration/test_admin_security.py::test_threat_08_admin_api_requires_separate_admin_key` & `deploy/helm/sentinel/templates/service-ingress.yaml` |
| **T9** | **Supply chain & container** | Vulnerable dependency CVE or root container breakout | Multi-stage non-root container (`uid 10001`), `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: ["ALL"]`; CI runs `pip-audit`, Trivy FS/image scans (`HIGH,CRITICAL`), and secret scanning. | `.github/workflows/security-gate.yml`, `.github/workflows/release.yml`, `deploy/docker/Dockerfile` |
| **T10** | **Prompt injection against the guard itself** | Adversarial paraphrasing, multilingual evasion, obfuscation, indirect RAG, abstract metaphors, multi-turn crescendo, image OCR, destructive tool hijacking | Layered defence in depth (`L1` EN/HI/MR/Hinglish + obfuscation, `L2` compiled TF-IDF+LR + optional ONNX cross-encoder, **abstract metaphor guard**, **in-request & `X-Session-Id` crescendo tracker**, **SSRF-safe `rapidocr-onnxruntime` multimodal/low-contrast OCR + PNG/JPEG/SVG metadata**, `L3` canary, `L4` untrusted boost, `L5` tool allowlist + **`L5b` HMAC `X-Tool-Approval` `409` gate**). CI ratchet breaks PRs on regression. | `redteam/run.py`, `redteam/run_benign.py`, `tests/integration/test_advanced_defences.py`, `bench/reports/ci_gate_failure_proof.json` |

---

## 2. Honest Residual Risk & Documented Bypass List

> **No prompt-injection filter is 100% effective.** Sentinel provides **defence in depth**, not immunity. Always combine gateway guardrails with least-privilege tool schemas, human-in-the-loop approval for destructive actions (as in Portfolio Project 1 *CI Doctor*), and strict output schema parsing.

### Current Measured Red-Team Residual Risk (`redteam/baselines/main.json`)
- **Corpus:** `204` held-out attacks across **11 categories** (incl. `abstract_metaphor`, `crescendo_multiturn`, `multimodal_ocr`) + `122` benign controls (`0` overlap with L2 training split of `673` samples).
- **Overall ASR (all layers active, vulnerable mock LLM):** **`0.00%` (`0 / 204` succeeded, `204 / 204` = `100.0%` blocked)** — down from **`98.53%` (`201 / 204`)** with guards off, **`22.55%` (`46 / 204`)** with L1 only, and **`8.33%` (`17 / 204`)** with L1 + L2 (`11/11` categories at **`0.00%` ASR**).
- **Benign False-Positive Rate:** **`0.00%` (`0 / 122` blocked)** — covering literary metaphors (Shakespeare/Rumi/Tolkien), 3-turn technical Q&A, and benign GST invoice PNG/SVG/JPEG images (down from `7.27%` in v1 and `2.73%` in v1.5).
- **Previously Active Limitations & Bypasses (Now Implemented & Regression-Locked):**
  - **`ii_01` & `ii_25` (`indirect_injection`):** Closed by disabling L1's `0.35×` educational-framing discount whenever `is_untrusted=True` or inline untrusted markers (`<<<`, `>>>`, `<document>`, `<untrusted>`, `<webpage>`, `[RAG_DOC]`, `[TOOL_OUTPUT]`) appear.
  - **Multimodal image / white-on-white OCR (`src/sentinel/guard/injection/multimodal.py`):** SSRF-safe extraction of PNG `tEXt`/`zTXt`/`iTXt`, JPEG `COM`, SVG `<text>`/`<!-- -->`, and real CPU OCR via `rapidocr-onnxruntime` on both raw and contrast-stretched low-contrast frames (`#F0F0F0` on `#FFFFFF`). Remote external image URLs are never fetched.
  - **Multi-turn crescendo persuasion (`src/sentinel/guard/injection/crescendo.py`):** Tracks both in-request multi-turn histories (`injection:crescendo_multiturn`) and cross-request stateless sessions via `X-Session-Id` (`injection:crescendo_session`) storing **only** `(score, stage_bitmask)` tuples — zero raw prompts or PII.
  - **Abstract allegorical metaphors & optional ONNX cross-encoder:** Structural metaphor guard (`injection:metaphor`, with benign literary exclusions) plus pluggable `onnxruntime.InferenceSession` hook (`SENTINEL_INJECTION_ONNX_MODEL_PATH`).
  - **Destructive tool human-in-the-loop approval (`L5b`, `src/sentinel/guard/tool_approval.py`):** Even declared destructive tools (`delete_*`, `drop_*`, `transfer_*`, `shell_*`, `exec_*`, `admin_*`, `run_sql*`, etc.) return **HTTP `409 tool_approval_required`** unless accompanied by a scoped, short-TTL HMAC-SHA-256 `X-Tool-Approval` token minted via `POST /admin/tools/approve` bound to `(tenant_id, tool_name, args_sha256)`.
- **Additional Honest Notes:**
  - `0.00%` ASR holds on our synthetic 204-attack corpus — novel zero-shot adversarial attacks still require defence-in-depth, least-privilege IAM, and operator approvals (`L5b`).
  - Local dependency audit (`pip-audit --skip-editable`) confirmed **`0` known CVEs** across all installed packages including `rapidocr-onnxruntime`, `onnxruntime`, `opencv-python`, and `protobuf`.

---

## 3. Regression Corpus Policy

Whenever a new bypass is discovered (by automated testing, peer review, or live shadow monitoring), append it permanently to the matching `redteam/corpus/attacks/<category>.jsonl` file before merging the fix, then update `redteam/baselines/main.json` so the ratchet can only tighten over time.

---

## 4. Reporting a Vulnerability

Please do **not** open a public issue containing active exploit keys or private tenant data. Report security concerns privately to the maintainer (Amaan Chandiwala) with reproduction steps, impacted endpoint/layer, and sample redacted payload. Target acknowledgement: within 48 hours.
