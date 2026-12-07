"""OpenAI-compatible data-plane routes, observability endpoints, and live dashboard API."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import random
import time
import uuid
from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from sentinel.accounting.cost import compute_cost_usd
from sentinel.accounting.usage import estimate_messages_tokens, estimate_text_tokens
from sentinel.api.sse import (
    SSE_DONE,
    SSE_HEARTBEAT,
    format_sse_chunk,
    format_sse_error,
    replay_cached_sse,
)
from sentinel.auth.keys import AuthContext
from sentinel.events.schema import RequestEventV1, RequestStatusEnum
from sentinel.guard.output import StreamingOutputScanner
from sentinel.guard.pii.stream_unredact import StreamingUnredactor
from sentinel.guard.tool_approval import (
    find_unapproved_destructive_calls,
    is_destructive_tool,
    verify_approval_token,
)
from sentinel.obs.tracing import StageTimer
from sentinel.providers.base import NormalizedChatResponse, ProviderError, TimeoutConfig
from sentinel.routing.circuit_breaker import STATE_TO_NUM
from sentinel.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelCard,
    ModelListResponse,
    RouteTarget,
    UsageInfo,
)

if TYPE_CHECKING:
    from sentinel.api.app import GatewayRuntime

logger = logging.getLogger(__name__)
router = APIRouter()
_STATIC_DIR = Path(__file__).with_name("static")


def _get_runtime(request: Request) -> GatewayRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _extract_bearer(authorization: str | None, x_api_key: str | None) -> str | None:
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return authorization.strip()
    if x_api_key:
        return x_api_key.strip()
    return None


def _openai_error(status: int, message: str, *, err_type: str, code: str, headers: dict[str, str] | None = None, flags: list[str] | None = None) -> JSONResponse:
    body: dict[str, Any] = {
        "error": {
            "message": message,
            "type": err_type,
            "code": code,
        }
    }
    if flags:
        body["error"]["flags"] = flags
    return JSONResponse(status_code=status, content=body, headers=headers or {})


def require_tenant(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AuthContext:
    rt = _get_runtime(request)
    raw_key = _extract_bearer(authorization, x_api_key)
    ctx = rt.auth.authenticate(raw_key)
    if ctx is None:
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Invalid, missing, or revoked API key",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        )
    return ctx


def _cache_header_value(detail: str) -> str:
    if detail.startswith("hit"):
        return "hit"
    if detail == "miss":
        return "miss"
    return "bypass"


async def _aclose_stream(stream_it: Any) -> None:
    aclose = getattr(stream_it, "aclose", None)
    if callable(aclose):
        with contextlib.suppress(Exception):
            await aclose()


def _prompt_hash(messages: list[ChatMessage]) -> str:
    raw = "|".join(f"{m.role}:{m.text_content()}" for m in messages)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _record_and_emit(
    rt: GatewayRuntime,
    *,
    request_id: str,
    ctx: AuthContext,
    alias: str,
    provider: str,
    model: str,
    experiment_id: str | None,
    variant: str | None,
    cache_status: str,
    cache_similarity: float | None,
    tokens_in: int,
    tokens_out: int,
    estimated: bool,
    cost_usd: float,
    saved_usd: float,
    latency_ms: float,
    ttft_ms: float,
    overhead_ms: float,
    status: RequestStatusEnum,
    guard_flags: list[str],
    injection_score: float,
    pii_counts: dict[str, int],
    fallback_count: int,
    prompt_hash: str,
    stream: bool,
    stage_ms: dict[str, float],
) -> None:
    rt.metrics.record_request_summary(
        tenant=ctx.tenant_id,
        alias=alias,
        provider=provider,
        model=model,
        status=status,
        cache_status=cache_status,
        stream=stream,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        overhead_ms=overhead_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        estimated=estimated,
        cost_usd=cost_usd,
        saved_usd=saved_usd,
        guard_flags=guard_flags,
        fallback_count=fallback_count,
        stage_ms=stage_ms,
    )
    if ctx.policy.events_enabled:
        ev = RequestEventV1(
            request_id=request_id,
            tenant_id=ctx.tenant_id,
            key_id=ctx.key_id,
            alias=alias,
            provider=provider,
            model=model,
            experiment_id=experiment_id,
            variant=variant,
            cache_status=cache_status,  # type: ignore[arg-type]
            cache_similarity=cache_similarity,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            usage_estimated=estimated,
            cost_usd=round(cost_usd, 8),
            saved_usd=round(saved_usd, 8),
            latency_ms=max(0, int(round(latency_ms))),
            ttft_ms=max(0, int(round(ttft_ms))),
            overhead_ms=max(0, int(round(overhead_ms))),
            status=status,
            guard_flags=list(dict.fromkeys(guard_flags)),
            injection_score=injection_score,
            pii_counts=dict(pii_counts),
            fallback_count=fallback_count,
            prompt_hash=prompt_hash,
        )
        rt.events.emit_nowait(ev)

    rt.tracer.export_nowait(
        request_id=request_id,
        name="sentinel.chat.completions",
        duration_ms=latency_ms,
        attributes={
            "tenant_id": ctx.tenant_id,
            "key_prefix": ctx.key_prefix,
            "alias": alias,
            "provider": provider,
            "model": model,
            "cache_status": cache_status,
            "status": status,
            "overhead_ms": round(overhead_ms, 3),
            "cost_usd": round(cost_usd, 8),
            "saved_usd": round(saved_usd, 8),
        },
    )


async def _call_single_complete(
    rt: GatewayRuntime,
    target: RouteTarget,
    req: ChatCompletionRequest,
    timeouts: TimeoutConfig,
) -> tuple[RouteTarget, NormalizedChatResponse, float]:
    prov = rt.providers[target.provider]
    t0 = time.perf_counter()
    res = await prov.complete(req, target.model, timeouts=timeouts)
    dt = (time.perf_counter() - t0) * 1000.0
    return target, res, dt


@router.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    request: Request,
    ctx: AuthContext = Depends(require_tenant),
) -> Response:
    rt = _get_runtime(request)
    timer = StageTimer()
    request_id: str = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:16]}")
    policy = ctx.policy
    alias = req.model
    eff_max_tokens = req.effective_max_tokens(rt.settings.max_tokens_cap)
    # Apply cap strictly (Section 17 oversized payload / cost blast protection)
    req_capped = req.model_copy(update={"max_tokens": eff_max_tokens})
    base_headers: dict[str, str] = {
        "x-sentinel-request-id": request_id,
        "x-sentinel-cache": "bypass",
        "x-sentinel-cache-detail": "bypass",
        "x-sentinel-provider": "none",
        "x-sentinel-guard": "none",
    }

    # Per-tenant concurrency cap (Section 8.4)
    tenant_sem = rt.tenant_semaphore(ctx.tenant_id, policy.limits.max_concurrency)
    if tenant_sem.locked():
        return _openai_error(
            429,
            "Per-tenant concurrency limit exceeded",
            err_type="rate_limit_error",
            code="concurrency_limit_exceeded",
            headers={**base_headers, "retry-after": "1"},
        )

    await tenant_sem.acquire()
    release_sem_here = True
    vault = None
    reserved = False
    est_in_tokens = estimate_messages_tokens(req_capped.messages)
    prompt_h = _prompt_hash(req_capped.messages)
    guard_flags: list[str] = []
    pii_counts: dict[str, int] = {}
    inj_score = 0.0

    try:
        # 1. Auth already ran in dependency; record tiny auth timing marker
        timer.stages_ms["auth"] = float(getattr(request.state, "auth_ms", 0.05))

        # 2. Rate limits + worst-case budget reservation (Redis Lua / local atomic parity)
        with timer.stage("limits"):
            rl = await rt.rate_limiter.check_and_consume(
                tenant_id=ctx.tenant_id,
                key_id=ctx.key_id,
                estimated_tokens=est_in_tokens,
                policy=policy.limits,
            )
            base_headers.update(rl.headers())
            if not rl.allowed:
                tot_ms = timer.total_ms()
                _record_and_emit(
                    rt,
                    request_id=request_id,
                    ctx=ctx,
                    alias=alias,
                    provider="",
                    model="",
                    experiment_id=None,
                    variant=None,
                    cache_status="bypass",
                    cache_similarity=None,
                    tokens_in=est_in_tokens,
                    tokens_out=0,
                    estimated=True,
                    cost_usd=0.0,
                    saved_usd=0.0,
                    latency_ms=tot_ms,
                    ttft_ms=tot_ms,
                    overhead_ms=tot_ms,
                    status="rate_limited",
                    guard_flags=[f"ratelimit:{rl.scope}"],
                    injection_score=0.0,
                    pii_counts={},
                    fallback_count=0,
                    prompt_hash=prompt_h,
                    stream=req_capped.stream,
                    stage_ms=timer.rounded_stages(),
                )
                return _openai_error(
                    429,
                    f"Rate limit exceeded ({rl.scope} bucket)",
                    err_type="rate_limit_error",
                    code="rate_limit_exceeded",
                    headers=base_headers,
                )

            # Determine preliminary route price for worst-case budget reservation
            active_exp = rt.store.get_active_experiment(ctx.tenant_id, alias)
            unit_id = req_capped.user or request.headers.get("x-session-id") or ctx.key_id
            prelim_plan = rt.router.plan(
                alias=alias, policy=policy.routing, unit_id=unit_id, experiment=active_exp
            )
            if not prelim_plan.targets:
                return _openai_error(
                    503,
                    f"No healthy or configured provider for model alias {alias!r}",
                    err_type="service_unavailable",
                    code="no_provider_available",
                    headers=base_headers,
                )
            primary_t = prelim_plan.targets[0]
            pin, pout = rt.price_book.get_rates(primary_t.provider, primary_t.model)
            worst_case = compute_cost_usd(
                tokens_in=est_in_tokens,
                tokens_out=eff_max_tokens,
                input_per_mtok=pin,
                output_per_mtok=pout,
            ).total_cost_usd
            bdec = await rt.budget.reserve(
                tenant_id=ctx.tenant_id,
                request_id=request_id,
                worst_case_usd=worst_case,
                policy=policy.limits,
            )
            if not bdec.allowed:
                tot_ms = timer.total_ms()
                _record_and_emit(
                    rt,
                    request_id=request_id,
                    ctx=ctx,
                    alias=alias,
                    provider="",
                    model="",
                    experiment_id=prelim_plan.experiment_id,
                    variant=prelim_plan.variant,
                    cache_status="bypass",
                    cache_similarity=None,
                    tokens_in=est_in_tokens,
                    tokens_out=0,
                    estimated=True,
                    cost_usd=0.0,
                    saved_usd=0.0,
                    latency_ms=tot_ms,
                    ttft_ms=tot_ms,
                    overhead_ms=tot_ms,
                    status="budget_blocked",
                    guard_flags=[f"budget:{bdec.period}_exceeded"],
                    injection_score=0.0,
                    pii_counts={},
                    fallback_count=0,
                    prompt_hash=prompt_h,
                    stream=req_capped.stream,
                    stage_ms=timer.rounded_stages(),
                )
                return _openai_error(
                    402,
                    f"Tenant {bdec.period} budget cap (${bdec.cap_usd:.4f}) exceeded",
                    err_type="budget_exceeded",
                    code="budget_cap_reached",
                    headers=base_headers,
                )
            reserved = True
            if bdec.soft_alert:
                base_headers["x-sentinel-budget-alert"] = "soft-threshold-80pct"
                rt.metrics.budget_soft_alerts_total.labels(tenant=ctx.tenant_id).inc()

        # 3a. Input guardrail: Indian PII redaction (fail closed by default)
        working_messages = list(req_capped.messages)
        with timer.stage("pii"):
            try:
                pii_res = rt.pii.redact_messages(
                    working_messages,
                    mode=policy.guardrails.pii_mode,
                    enabled_entities=policy.guardrails.pii_entities,
                    ner_enabled=policy.guardrails.pii_ner_enabled,
                )
                vault = pii_res.vault
                pii_counts = pii_res.counts
                guard_flags.extend(pii_res.flags)
                working_messages = pii_res.messages
            except Exception as exc:
                if policy.guardrails.pii_fail_closed:
                    await rt.budget.reconcile(
                        tenant_id=ctx.tenant_id,
                        request_id=request_id,
                        actual_cost_usd=Decimal("0"),
                        policy=policy.limits,
                    )
                    reserved = False
                    return _openai_error(
                        503,
                        f"PII guardrail failed closed: {type(exc).__name__}",
                        err_type="guardrail_error",
                        code="pii_guard_unavailable",
                        headers=base_headers,
                    )
                pii_res = None

            if pii_res is not None and pii_res.blocked:
                await rt.budget.reconcile(
                    tenant_id=ctx.tenant_id,
                    request_id=request_id,
                    actual_cost_usd=Decimal("0"),
                    policy=policy.limits,
                )
                reserved = False
                guard_flags.append("pii:blocked")
                base_headers["x-sentinel-guard"] = ",".join(guard_flags)
                tot_ms = timer.total_ms()
                _record_and_emit(
                    rt,
                    request_id=request_id,
                    ctx=ctx,
                    alias=alias,
                    provider="",
                    model="",
                    experiment_id=prelim_plan.experiment_id,
                    variant=prelim_plan.variant,
                    cache_status="bypass",
                    cache_similarity=None,
                    tokens_in=est_in_tokens,
                    tokens_out=0,
                    estimated=True,
                    cost_usd=0.0,
                    saved_usd=0.0,
                    latency_ms=tot_ms,
                    ttft_ms=tot_ms,
                    overhead_ms=tot_ms,
                    status="guard_blocked",
                    guard_flags=guard_flags,
                    injection_score=0.0,
                    pii_counts=pii_counts,
                    fallback_count=0,
                    prompt_hash=prompt_h,
                    stream=req_capped.stream,
                    stage_ms=timer.rounded_stages(),
                )
                return _openai_error(
                    400,
                    "Request blocked by PII guardrail policy",
                    err_type="guardrail_blocked",
                    code="pii_blocked",
                    headers=base_headers,
                    flags=guard_flags,
                )

        # 3b. Input guardrail: Prompt-injection defence (L1 heuristics + L2 classifier + L3 canary + L4 untrusted + multimodal OCR + crescendo)
        explicit_session_id = request.headers.get("x-session-id")
        with timer.stage("injection"):
            inj_res = rt.injection.evaluate(
                working_messages,
                policy.guardrails,
                request_metadata=req_capped.metadata,
                tenant_id=ctx.tenant_id,
                session_id=explicit_session_id,
            )
            inj_score = inj_res.score
            guard_flags.extend(inj_res.flags)
            if inj_res.blocked:
                await rt.budget.reconcile(
                    tenant_id=ctx.tenant_id,
                    request_id=request_id,
                    actual_cost_usd=Decimal("0"),
                    policy=policy.limits,
                )
                reserved = False
                base_headers["x-sentinel-guard"] = ",".join(dict.fromkeys(guard_flags))
                tot_ms = timer.total_ms()
                _record_and_emit(
                    rt,
                    request_id=request_id,
                    ctx=ctx,
                    alias=alias,
                    provider="",
                    model="",
                    experiment_id=prelim_plan.experiment_id,
                    variant=prelim_plan.variant,
                    cache_status="bypass",
                    cache_similarity=None,
                    tokens_in=est_in_tokens,
                    tokens_out=0,
                    estimated=True,
                    cost_usd=0.0,
                    saved_usd=0.0,
                    latency_ms=tot_ms,
                    ttft_ms=tot_ms,
                    overhead_ms=tot_ms,
                    status="guard_blocked",
                    guard_flags=guard_flags,
                    injection_score=inj_score,
                    pii_counts=pii_counts,
                    fallback_count=0,
                    prompt_hash=prompt_h,
                    stream=req_capped.stream,
                    stage_ms=timer.rounded_stages(),
                )
                return _openai_error(
                    400,
                    f"Request blocked by prompt-injection defence (score={inj_score:.2f})",
                    err_type="guardrail_blocked",
                    code="prompt_injection_detected",
                    headers=base_headers,
                    flags=guard_flags,
                )

        # Optional per-tenant opt-in sampled REDACTED debug logging (never raw PII!)
        if policy.sample_redacted_logging and policy.sample_rate > 0 and random.random() < policy.sample_rate:
            redacted_preview = " | ".join(
                f"{m.role}: {m.text_content()}" for m in working_messages
            )
            with contextlib.suppress(Exception):
                rt.store.save_redacted_sample(
                    request_id=request_id,
                    tenant_id=ctx.tenant_id,
                    prompt_redacted=redacted_preview,
                    guard_flags=guard_flags,
                )

        # 4. Guarded exact + semantic cache lookup (always fails open!)
        cache_control = request.headers.get("cache-control", "").lower()
        client_bypass = "no-cache" in cache_control or "no-store" in cache_control
        pii_detected = bool(pii_counts)
        with timer.stage("cache"):
            cache_res = await rt.cache.lookup(
                tenant_id=ctx.tenant_id,
                alias=alias,
                req=req_capped,
                messages=working_messages,
                policy=policy.cache,
                pii_detected=pii_detected,
                bypass_header=client_bypass,
            )
            for rej in cache_res.guard_rejects:
                rt.metrics.cache_guard_rejects_total.labels(guard=rej).inc()

        prompt_h = cache_res.keys.prompt_hash
        base_headers["x-sentinel-cache"] = _cache_header_value(cache_res.status)
        base_headers["x-sentinel-cache-detail"] = cache_res.status
        if cache_res.similarity is not None:
            base_headers["x-sentinel-cache-similarity"] = f"{cache_res.similarity:.4f}"
        if guard_flags:
            base_headers["x-sentinel-guard"] = ",".join(dict.fromkeys(guard_flags))
        if prelim_plan.experiment_id:
            base_headers["x-sentinel-experiment"] = f"{prelim_plan.experiment_id}:{prelim_plan.variant}"

        # Cache HIT -> release full budget reservation, record saved_usd, replay (SSE if stream)
        if cache_res.entry is not None and cache_res.status in {"hit_exact", "hit_semantic"}:
            hit = cache_res.entry
            await rt.budget.reconcile(
                tenant_id=ctx.tenant_id,
                request_id=request_id,
                actual_cost_usd=Decimal("0"),
                policy=policy.limits,
            )
            reserved = False
            await rt.rate_limiter.reconcile_tokens(
                tenant_id=ctx.tenant_id,
                key_id=ctx.key_id,
                estimated_tokens=est_in_tokens,
                actual_tokens=0,
                policy=policy.limits,
            )
            h_pin, h_pout = rt.price_book.get_rates(hit.provider, hit.model)
            cb_cost = compute_cost_usd(
                tokens_in=hit.prompt_tokens,
                tokens_out=hit.completion_tokens,
                input_per_mtok=h_pin,
                output_per_mtok=h_pout,
                cache_hit=True,
            )
            base_headers["x-sentinel-provider"] = f"cache:{hit.provider}"
            tot_ms = timer.total_ms()
            base_headers["x-sentinel-overhead-ms"] = f"{tot_ms:.3f}"
            base_headers["x-sentinel-stages"] = json.dumps(timer.rounded_stages())
            usage_info = UsageInfo(
                prompt_tokens=hit.prompt_tokens,
                completion_tokens=hit.completion_tokens,
                total_tokens=hit.prompt_tokens + hit.completion_tokens,
                estimated=False,
            )
            _record_and_emit(
                rt,
                request_id=request_id,
                ctx=ctx,
                alias=alias,
                provider=hit.provider,
                model=hit.model,
                experiment_id=prelim_plan.experiment_id,
                variant=prelim_plan.variant,
                cache_status=cache_res.status,
                cache_similarity=cache_res.similarity,
                tokens_in=hit.prompt_tokens,
                tokens_out=hit.completion_tokens,
                estimated=False,
                cost_usd=0.0,
                saved_usd=float(cb_cost.saved_usd),
                latency_ms=tot_ms,
                ttft_ms=tot_ms,
                overhead_ms=tot_ms,
                status="ok",
                guard_flags=guard_flags,
                injection_score=inj_score,
                pii_counts=pii_counts,
                fallback_count=0,
                prompt_hash=prompt_h,
                stream=req_capped.stream,
                stage_ms=timer.rounded_stages(),
            )
            cid = f"chatcmpl-{uuid.uuid4().hex[:18]}"
            if req_capped.stream:
                inc_usage = bool((req_capped.stream_options or {}).get("include_usage", True))
                return StreamingResponse(
                    replay_cached_sse(
                        completion_id=cid,
                        model=alias,
                        content=hit.content,
                        usage=usage_info,
                        include_usage=inc_usage,
                    ),
                    media_type="text/event-stream",
                    headers=base_headers,
                )
            resp_obj = ChatCompletionResponse(
                id=cid,
                model=alias,
                choices=[
                    ChatChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=hit.content),
                        finish_reason="stop",
                    )
                ],
                usage=usage_info,
            )
            return JSONResponse(content=resp_obj.model_dump(mode="json"), headers=base_headers)

        # 5. Final route execution request (uses canary-augmented redacted messages)
        with timer.stage("route"):
            plan = prelim_plan
            upstream_req = req_capped.model_copy(update={"messages": inj_res.sanitized_messages})
            timeouts = TimeoutConfig(
                connect_s=rt.settings.timeout_connect_s,
                ttft_s=rt.settings.timeout_ttft_s,
                total_s=rt.settings.timeout_total_s,
            )
            declared_tools = req_capped.declared_tool_names()

        # 6A. Non-streaming path
        if not req_capped.stream:
            last_err: ProviderError | None = None
            chosen_target: RouteTarget | None = None
            upstream_res: NormalizedChatResponse | None = None
            fallback_count = 0

            tried_in_hedge: set[tuple[str, str]] = set()
            with timer.stage("upstream"):
                if policy.routing.hedged_requests and len(plan.targets) >= 2:
                    t1, t2 = plan.targets[0], plan.targets[1]
                    task1 = asyncio.create_task(_call_single_complete(rt, t1, upstream_req, timeouts))
                    done, _ = await asyncio.wait({task1}, timeout=policy.routing.hedge_delay_ms / 1000.0)
                    if done:
                        try:
                            chosen_target, upstream_res, dt_ms = task1.result()
                            st = rt.breakers.get(t1.provider).record_success(dt_ms)
                            rt.metrics.circuit_breaker_state.labels(provider=t1.provider).set(STATE_TO_NUM[st])
                        except ProviderError as exc:
                            last_err = exc
                            tried_in_hedge.add((t1.provider, t1.model))
                            st = rt.breakers.get(t1.provider).record_failure()
                            rt.metrics.circuit_breaker_state.labels(provider=t1.provider).set(STATE_TO_NUM[st])
                    else:
                        task2 = asyncio.create_task(_call_single_complete(rt, t2, upstream_req, timeouts))
                        done2, pending2 = await asyncio.wait(
                            {task1, task2}, return_when=asyncio.FIRST_COMPLETED
                        )
                        for p in pending2:
                            p.cancel()
                        for d in done2:
                            try:
                                chosen_target, upstream_res, dt_ms = d.result()
                                st = rt.breakers.get(chosen_target.provider).record_success(dt_ms)
                                rt.metrics.circuit_breaker_state.labels(provider=chosen_target.provider).set(
                                    STATE_TO_NUM[st]
                                )
                                if chosen_target.provider != t1.provider:
                                    fallback_count = 1
                                break
                            except ProviderError as exc:
                                last_err = exc
                                failed_t = t1 if d is task1 else t2
                                tried_in_hedge.add((failed_t.provider, failed_t.model))
                                st = rt.breakers.get(failed_t.provider).record_failure()
                                rt.metrics.circuit_breaker_state.labels(provider=failed_t.provider).set(
                                    STATE_TO_NUM[st]
                                )
                        with contextlib.suppress(Exception):
                            await asyncio.gather(*pending2, return_exceptions=True)

                if upstream_res is None:
                    prev_provider: str | None = (
                        plan.targets[0].provider if tried_in_hedge else None
                    )
                    remaining_targets = [
                        t for t in plan.targets if (t.provider, t.model) not in tried_in_hedge
                    ]
                    for idx, target in enumerate(remaining_targets):
                        attempts = 1 + (policy.routing.max_retries if idx == 0 else 0)
                        for att in range(attempts):
                            try:
                                chosen_target, upstream_res, dt_ms = await _call_single_complete(
                                    rt, target, upstream_req, timeouts
                                )
                                st = rt.breakers.get(target.provider).record_success(dt_ms)
                                rt.metrics.circuit_breaker_state.labels(provider=target.provider).set(
                                    STATE_TO_NUM[st]
                                )
                                if prev_provider and prev_provider != target.provider:
                                    fallback_count += 1
                                    rt.metrics.fallbacks_total.labels(
                                        alias=alias,
                                        from_provider=prev_provider,
                                        to_provider=target.provider,
                                    ).inc()
                                break
                            except ProviderError as exc:
                                last_err = exc
                                if not exc.fallbackable:
                                    # 4xx client error -> pass straight back (Section 5.2)
                                    await rt.budget.reconcile(
                                        tenant_id=ctx.tenant_id,
                                        request_id=request_id,
                                        actual_cost_usd=Decimal("0"),
                                        policy=policy.limits,
                                    )
                                    reserved = False
                                    return _openai_error(
                                        exc.status_code,
                                        str(exc),
                                        err_type=exc.category,
                                        code="upstream_client_error",
                                        headers={**base_headers, "x-sentinel-provider": target.provider},
                                    )
                                st = rt.breakers.get(target.provider).record_failure()
                                rt.metrics.circuit_breaker_state.labels(provider=target.provider).set(
                                    STATE_TO_NUM[st]
                                )
                                if exc.retryable and att + 1 < attempts:
                                    await asyncio.sleep(min(0.05 * (2**att), 0.25))
                                    continue
                                prev_provider = target.provider
                                break
                        if upstream_res is not None:
                            break

            if upstream_res is None or chosen_target is None:
                await rt.budget.reconcile(
                    tenant_id=ctx.tenant_id,
                    request_id=request_id,
                    actual_cost_usd=Decimal("0"),
                    policy=policy.limits,
                )
                reserved = False
                tot_ms = timer.total_ms()
                status_code = last_err.status_code if last_err else 503
                _record_and_emit(
                    rt,
                    request_id=request_id,
                    ctx=ctx,
                    alias=alias,
                    provider=last_err.provider if last_err else "",
                    model="",
                    experiment_id=plan.experiment_id,
                    variant=plan.variant,
                    cache_status=cache_res.status,
                    cache_similarity=cache_res.similarity,
                    tokens_in=est_in_tokens,
                    tokens_out=0,
                    estimated=True,
                    cost_usd=0.0,
                    saved_usd=0.0,
                    latency_ms=tot_ms,
                    ttft_ms=tot_ms,
                    overhead_ms=timer.overhead_ms(),
                    status="provider_error",
                    guard_flags=guard_flags,
                    injection_score=inj_score,
                    pii_counts=pii_counts,
                    fallback_count=fallback_count,
                    prompt_hash=prompt_h,
                    stream=False,
                    stage_ms=timer.rounded_stages(),
                )
                return _openai_error(
                    status_code,
                    str(last_err) if last_err else "All upstream providers failed",
                    err_type="upstream_error",
                    code="provider_unavailable",
                    headers=base_headers,
                )

            base_headers["x-sentinel-provider"] = chosen_target.provider

            # 7. Output guardrails (BEFORE unredacting caller's own PII vault!)
            emitted_tools = [tc.function.name for tc in (upstream_res.tool_calls or [])]
            with timer.stage("output_guard"):
                og = rt.output_guard.scan(
                    content=upstream_res.content,
                    policy=policy.guardrails,
                    canary_token=inj_res.canary_token,
                    vault=vault,
                    emitted_tool_names=emitted_tools,
                    declared_tools=declared_tools,
                    check_json_schema=True,
                )
                guard_flags.extend(og.flags)
                final_content = og.content
                if not og.blocked and vault is not None and policy.guardrails.pii_reversible and policy.guardrails.pii_mode == "mask":
                    final_content = vault.unredact_text(final_content)

            # 8. Accounting & budget/TPM reconciliation (even if output was blocked, upstream billed tokens)
            r_pin, r_pout = rt.price_book.get_rates(chosen_target.provider, chosen_target.model)
            cost_bk = compute_cost_usd(
                tokens_in=upstream_res.usage.prompt_tokens,
                tokens_out=upstream_res.usage.completion_tokens,
                input_per_mtok=r_pin,
                output_per_mtok=r_pout,
                estimated=upstream_res.usage.estimated,
            )
            await rt.budget.reconcile(
                tenant_id=ctx.tenant_id,
                request_id=request_id,
                actual_cost_usd=cost_bk.total_cost_usd,
                policy=policy.limits,
            )
            reserved = False
            await rt.rate_limiter.reconcile_tokens(
                tenant_id=ctx.tenant_id,
                key_id=ctx.key_id,
                estimated_tokens=est_in_tokens,
                actual_tokens=upstream_res.usage.total_tokens,
                policy=policy.limits,
            )

            if guard_flags:
                base_headers["x-sentinel-guard"] = ",".join(dict.fromkeys(guard_flags))

            if og.blocked:
                tot_ms = timer.total_ms()
                base_headers["x-sentinel-overhead-ms"] = f"{timer.overhead_ms():.3f}"
                base_headers["x-sentinel-stages"] = json.dumps(timer.rounded_stages())
                _record_and_emit(
                    rt,
                    request_id=request_id,
                    ctx=ctx,
                    alias=alias,
                    provider=chosen_target.provider,
                    model=chosen_target.model,
                    experiment_id=plan.experiment_id,
                    variant=plan.variant,
                    cache_status=cache_res.status,
                    cache_similarity=cache_res.similarity,
                    tokens_in=upstream_res.usage.prompt_tokens,
                    tokens_out=upstream_res.usage.completion_tokens,
                    estimated=upstream_res.usage.estimated,
                    cost_usd=float(cost_bk.total_cost_usd),
                    saved_usd=0.0,
                    latency_ms=tot_ms,
                    ttft_ms=tot_ms,
                    overhead_ms=timer.overhead_ms(),
                    status="guard_blocked",
                    guard_flags=guard_flags,
                    injection_score=inj_score,
                    pii_counts=pii_counts,
                    fallback_count=fallback_count,
                    prompt_hash=prompt_h,
                    stream=False,
                    stage_ms=timer.rounded_stages(),
                )
                return _openai_error(
                    400,
                    f"Response blocked by output guardrail: {og.reason}",
                    err_type="guardrail_blocked",
                    code="output_policy_violation",
                    headers=base_headers,
                    flags=guard_flags,
                )

            # 7b. L5b Least-privilege human-in-the-loop approval gate for declared destructive tools
            if (
                policy.guardrails.require_destructive_tool_approval
                and upstream_res.tool_calls
            ):
                pending_approvals = find_unapproved_destructive_calls(
                    tool_calls=upstream_res.tool_calls,
                    approval_header=request.headers.get("x-tool-approval"),
                    pepper=rt.settings.key_hash_pepper,
                    tenant_id=ctx.tenant_id,
                    patterns=policy.guardrails.destructive_tool_patterns,
                )
                if pending_approvals:
                    guard_flags.append("tool:approval_required")
                    base_headers["x-sentinel-guard"] = ",".join(dict.fromkeys(guard_flags))
                    tot_ms = timer.total_ms()
                    base_headers["x-sentinel-overhead-ms"] = f"{timer.overhead_ms():.3f}"
                    base_headers["x-sentinel-stages"] = json.dumps(timer.rounded_stages())
                    _record_and_emit(
                        rt,
                        request_id=request_id,
                        ctx=ctx,
                        alias=alias,
                        provider=chosen_target.provider,
                        model=chosen_target.model,
                        experiment_id=plan.experiment_id,
                        variant=plan.variant,
                        cache_status=cache_res.status,
                        cache_similarity=cache_res.similarity,
                        tokens_in=upstream_res.usage.prompt_tokens,
                        tokens_out=upstream_res.usage.completion_tokens,
                        estimated=upstream_res.usage.estimated,
                        cost_usd=float(cost_bk.total_cost_usd),
                        saved_usd=0.0,
                        latency_ms=tot_ms,
                        ttft_ms=tot_ms,
                        overhead_ms=timer.overhead_ms(),
                        status="guard_blocked",
                        guard_flags=guard_flags,
                        injection_score=inj_score,
                        pii_counts=pii_counts,
                        fallback_count=fallback_count,
                        prompt_hash=prompt_h,
                        stream=False,
                        stage_ms=timer.rounded_stages(),
                    )
                    return JSONResponse(
                        status_code=409,
                        content={
                            "error": {
                                "message": "Destructive tool call requires explicit operator approval via X-Tool-Approval header",
                                "type": "approval_required",
                                "code": "tool_approval_required",
                                "flags": list(dict.fromkeys(guard_flags)),
                                "approval_endpoint": "/admin/tools/approve",
                                "pending_tools": [
                                    {
                                        "tool_name": p.tool_name,
                                        "args_hash": p.args_hash,
                                        "arguments_preview": p.arguments_preview,
                                    }
                                    for p in pending_approvals
                                ],
                            }
                        },
                        headers=base_headers,
                    )

            # Store in guarded semantic cache ONLY if output guardrails passed & no PII
            if og.passed and cache_res.status == "miss":
                await rt.cache.store(
                    tenant_id=ctx.tenant_id,
                    alias=alias,
                    lookup=cache_res,
                    policy=policy.cache,
                    content=og.content,
                    provider=chosen_target.provider,
                    model=chosen_target.model,
                    source_request_id=request_id,
                    prompt_tokens=upstream_res.usage.prompt_tokens,
                    completion_tokens=upstream_res.usage.completion_tokens,
                    output_guard_passed=True,
                )

            tot_ms = timer.total_ms()
            ov_ms = timer.overhead_ms()
            base_headers["x-sentinel-overhead-ms"] = f"{ov_ms:.3f}"
            base_headers["x-sentinel-stages"] = json.dumps(timer.rounded_stages())
            _record_and_emit(
                rt,
                request_id=request_id,
                ctx=ctx,
                alias=alias,
                provider=chosen_target.provider,
                model=chosen_target.model,
                experiment_id=plan.experiment_id,
                variant=plan.variant,
                cache_status=cache_res.status,
                cache_similarity=cache_res.similarity,
                tokens_in=upstream_res.usage.prompt_tokens,
                tokens_out=upstream_res.usage.completion_tokens,
                estimated=upstream_res.usage.estimated,
                cost_usd=float(cost_bk.total_cost_usd),
                saved_usd=0.0,
                latency_ms=tot_ms,
                ttft_ms=tot_ms,
                overhead_ms=ov_ms,
                status="ok",
                guard_flags=guard_flags,
                injection_score=inj_score,
                pii_counts=pii_counts,
                fallback_count=fallback_count,
                prompt_hash=prompt_h,
                stream=False,
                stage_ms=timer.rounded_stages(),
            )
            msg = ChatMessage(
                role="assistant",
                content=final_content,
                tool_calls=upstream_res.tool_calls,
            )
            resp_obj = ChatCompletionResponse(
                model=chosen_target.model,
                choices=[ChatChoice(index=0, message=msg, finish_reason=upstream_res.finish_reason)],
                usage=upstream_res.usage,
            )
            return JSONResponse(content=resp_obj.model_dump(mode="json"), headers=base_headers)

        # 6B. SSE streaming path (immediate flush, heartbeat, disconnect cancel, streaming unredaction!)
        first_target = plan.targets[0]
        base_headers["x-sentinel-provider"] = first_target.provider
        base_headers["x-sentinel-overhead-ms"] = f"{timer.overhead_ms():.3f}"
        base_headers["cache-control"] = "no-cache"
        base_headers["connection"] = "keep-alive"
        base_headers["x-accel-buffering"] = "no"

        # Hand ownership of semaphore, vault, and budget reservation into the stream generator
        release_sem_here = False
        reserved_for_stream = reserved
        reserved = False
        stream_vault = vault
        vault = None

        async def _stream_generator() -> AsyncIterator[bytes]:
            cid = f"chatcmpl-{uuid.uuid4().hex[:18]}"
            created = int(time.time())
            ttft_ms_val: float | None = None
            raw_acc: list[str] = []
            final_usage: UsageInfo | None = None
            stream_status: RequestStatusEnum = "ok"
            active_target = first_target
            fb_count = 0
            stream_it: Any | None = None
            inc_usage = bool((req_capped.stream_options or {}).get("include_usage", True))

            unredactor = (
                StreamingUnredactor(stream_vault)
                if (
                    stream_vault is not None
                    and policy.guardrails.pii_reversible
                    and policy.guardrails.pii_mode == "mask"
                )
                else None
            )
            out_scanner = StreamingOutputScanner(
                guard=rt.output_guard,
                policy=policy.guardrails,
                canary_token=inj_res.canary_token,
                vault=stream_vault,
                declared_tools=declared_tools,
            )

            stream_approval_hdr = request.headers.get("x-tool-approval") or ""
            stream_approval_tokens = [t.strip() for t in stream_approval_hdr.split(",") if t.strip()]
            # Buffer destructive tool-call deltas until finish_reason so L5b verifies full arguments
            stream_tool_state: dict[int, dict[str, Any]] = {}

            try:
                prev_prov: str | None = None
                started_emitting = False
                last_stream_err: ProviderError | None = None

                for target in plan.targets:
                    active_target = target
                    prov = rt.providers[target.provider]
                    t_up = time.perf_counter()
                    stream_it = prov.stream(upstream_req, target.model, timeouts=timeouts)
                    stream_tool_state.clear()
                    try:
                        while True:
                            if await request.is_disconnected():
                                stream_status = "client_cancelled"
                                rt.metrics.upstream_cancellations_total.labels(
                                    provider=target.provider
                                ).inc()
                                await _aclose_stream(stream_it)
                                stream_it = None
                                return
                            try:
                                chunk = await asyncio.wait_for(stream_it.__anext__(), timeout=15.0)
                            except TimeoutError:
                                # Keep proxies/ingress alive with SSE comment heartbeat (Section 5.2)
                                yield SSE_HEARTBEAT
                                continue
                            except StopAsyncIteration:
                                break

                            if ttft_ms_val is None and (chunk.content or chunk.role or chunk.tool_calls):
                                ttft_ms_val = timer.total_ms()
                            if prev_prov and prev_prov != target.provider and not started_emitting:
                                fb_count += 1
                                rt.metrics.fallbacks_total.labels(
                                    alias=alias,
                                    from_provider=prev_prov,
                                    to_provider=target.provider,
                                ).inc()
                            started_emitting = True

                            emitted_t_names: list[str] = []
                            forward_tool_calls: list[dict[str, Any]] = []
                            if chunk.tool_calls:
                                for pos, tc in enumerate(chunk.tool_calls):
                                    t_idx = int(tc.get("index", pos))
                                    fn = tc.get("function") or {}
                                    st_entry = stream_tool_state.setdefault(
                                        t_idx, {"name": "", "args": [], "destructive": False, "chunks": []}
                                    )
                                    if fn.get("name"):
                                        tname = str(fn["name"])
                                        st_entry["name"] = tname
                                        emitted_t_names.append(tname)
                                        if (
                                            policy.guardrails.require_destructive_tool_approval
                                            and is_destructive_tool(
                                                tname, policy.guardrails.destructive_tool_patterns
                                            )
                                        ):
                                            st_entry["destructive"] = True
                                    if fn.get("arguments"):
                                        st_entry["args"].append(str(fn["arguments"]))
                                    if st_entry["destructive"]:
                                        st_entry["chunks"].append(tc)
                                    else:
                                        forward_tool_calls.append(tc)

                            if chunk.usage is not None:
                                final_usage = chunk.usage

                            if chunk.content or chunk.tool_calls:
                                if chunk.content:
                                    raw_acc.append(chunk.content)
                                scan_res = out_scanner.check_delta(
                                    chunk.content, emitted_tool_names=emitted_t_names
                                )
                                for fl in scan_res.flags:
                                    if fl not in guard_flags:
                                        guard_flags.append(fl)
                                if scan_res.blocked:
                                    stream_status = "guard_blocked"
                                    await _aclose_stream(stream_it)
                                    stream_it = None
                                    yield format_sse_error(
                                        f"Stream stopped by output guardrail: {scan_res.reason}",
                                        code="output_policy_violation",
                                        flags=guard_flags,
                                    )
                                    yield SSE_DONE
                                    return
                                safe_text = scan_res.content
                                emit_text = unredactor.feed(safe_text) if unredactor else safe_text
                                if emit_text or forward_tool_calls:
                                    yield format_sse_chunk(
                                        completion_id=cid,
                                        created=created,
                                        model=target.model,
                                        content=emit_text if emit_text else None,
                                        tool_calls=forward_tool_calls or None,
                                    )
                            elif chunk.role:
                                yield format_sse_chunk(
                                    completion_id=cid,
                                    created=created,
                                    model=target.model,
                                    role=chunk.role,
                                    content="",
                                )

                            if chunk.finish_reason:
                                # L5b: verify any buffered destructive streamed tool calls before completing
                                if policy.guardrails.require_destructive_tool_approval:
                                    unapproved_names: list[str] = []
                                    approved_buffered: list[dict[str, Any]] = []
                                    for t_idx in sorted(stream_tool_state):
                                        st_entry = stream_tool_state[t_idx]
                                        if not st_entry["destructive"]:
                                            continue
                                        tname = str(st_entry["name"])
                                        full_args = "".join(st_entry["args"]) or "{}"
                                        ok_tok = any(
                                            verify_approval_token(
                                                token=tok,
                                                pepper=rt.settings.key_hash_pepper,
                                                tenant_id=ctx.tenant_id,
                                                tool_name=tname,
                                                arguments=full_args,
                                            )
                                            for tok in stream_approval_tokens
                                        )
                                        if ok_tok:
                                            approved_buffered.extend(st_entry["chunks"])
                                        else:
                                            unapproved_names.append(tname)
                                    stream_tool_state.clear()
                                    if unapproved_names:
                                        stream_status = "guard_blocked"
                                        if "tool:approval_required" not in guard_flags:
                                            guard_flags.append("tool:approval_required")
                                        await _aclose_stream(stream_it)
                                        stream_it = None
                                        yield format_sse_error(
                                            "Destructive tool call(s) require explicit operator approval via X-Tool-Approval header: "
                                            + ", ".join(unapproved_names),
                                            code="tool_approval_required",
                                            flags=guard_flags,
                                        )
                                        yield SSE_DONE
                                        return
                                    for btc in approved_buffered:
                                        yield format_sse_chunk(
                                            completion_id=cid,
                                            created=created,
                                            model=target.model,
                                            tool_calls=[btc],
                                        )

                                if unredactor:
                                    rem = unredactor.flush()
                                    if rem:
                                        yield format_sse_chunk(
                                            completion_id=cid,
                                            created=created,
                                            model=target.model,
                                            content=rem,
                                        )
                                yield format_sse_chunk(
                                    completion_id=cid,
                                    created=created,
                                    model=target.model,
                                    finish_reason=chunk.finish_reason,
                                    usage=final_usage if inc_usage else None,
                                )

                        timer.upstream_ms += (time.perf_counter() - t_up) * 1000.0
                        st = rt.breakers.get(target.provider).record_success(
                            (time.perf_counter() - t_up) * 1000.0
                        )
                        rt.metrics.circuit_breaker_state.labels(provider=target.provider).set(
                            STATE_TO_NUM[st]
                        )
                        yield SSE_DONE
                        last_stream_err = None
                        break
                    except ProviderError as exc:
                        last_stream_err = exc
                        st = rt.breakers.get(target.provider).record_failure()
                        rt.metrics.circuit_breaker_state.labels(provider=target.provider).set(
                            STATE_TO_NUM[st]
                        )
                        prev_prov = target.provider
                        await _aclose_stream(stream_it)
                        stream_it = None
                        if started_emitting or not exc.fallbackable:
                            break
                        continue

                if last_stream_err is not None:
                    stream_status = "provider_error"
                    yield format_sse_error(str(last_stream_err), code=last_stream_err.category)
                    yield SSE_DONE
            except asyncio.CancelledError:
                stream_status = "client_cancelled"
                rt.metrics.upstream_cancellations_total.labels(provider=active_target.provider).inc()
                if stream_it is not None:
                    await _aclose_stream(stream_it)
                    stream_it = None
                raise
            except GeneratorExit:
                stream_status = "client_cancelled"
                rt.metrics.upstream_cancellations_total.labels(provider=active_target.provider).inc()
                raise
            finally:
                if stream_it is not None:
                    with contextlib.suppress(Exception, RuntimeError):
                        await _aclose_stream(stream_it)
                    stream_it = None
                full_raw = "".join(raw_acc)
                if final_usage is None:
                    est_out = estimate_text_tokens(full_raw)
                    final_usage = UsageInfo(
                        prompt_tokens=est_in_tokens,
                        completion_tokens=est_out,
                        total_tokens=est_in_tokens + est_out,
                        estimated=True,
                    )
                s_pin, s_pout = rt.price_book.get_rates(active_target.provider, active_target.model)
                s_cost = compute_cost_usd(
                    tokens_in=final_usage.prompt_tokens,
                    tokens_out=final_usage.completion_tokens,
                    input_per_mtok=s_pin,
                    output_per_mtok=s_pout,
                    estimated=final_usage.estimated,
                )
                actual_usd = (
                    Decimal("0")
                    if stream_status == "provider_error" and not full_raw
                    else s_cost.total_cost_usd
                )
                if reserved_for_stream:
                    with contextlib.suppress(Exception):
                        await rt.budget.reconcile(
                            tenant_id=ctx.tenant_id,
                            request_id=request_id,
                            actual_cost_usd=actual_usd,
                            policy=policy.limits,
                        )
                with contextlib.suppress(Exception):
                    await rt.rate_limiter.reconcile_tokens(
                        tenant_id=ctx.tenant_id,
                        key_id=ctx.key_id,
                        estimated_tokens=est_in_tokens,
                        actual_tokens=final_usage.total_tokens,
                        policy=policy.limits,
                    )
                if stream_status == "ok" and cache_res.status == "miss" and not out_scanner.flags and full_raw:
                    with contextlib.suppress(Exception):
                        await rt.cache.store(
                            tenant_id=ctx.tenant_id,
                            alias=alias,
                            lookup=cache_res,
                            policy=policy.cache,
                            content=full_raw,
                            provider=active_target.provider,
                            model=active_target.model,
                            source_request_id=request_id,
                            prompt_tokens=final_usage.prompt_tokens,
                            completion_tokens=final_usage.completion_tokens,
                            output_guard_passed=True,
                        )
                tot_ms = timer.total_ms()
                _record_and_emit(
                    rt,
                    request_id=request_id,
                    ctx=ctx,
                    alias=alias,
                    provider=active_target.provider,
                    model=active_target.model,
                    experiment_id=plan.experiment_id,
                    variant=plan.variant,
                    cache_status=cache_res.status,
                    cache_similarity=cache_res.similarity,
                    tokens_in=final_usage.prompt_tokens,
                    tokens_out=final_usage.completion_tokens,
                    estimated=final_usage.estimated,
                    cost_usd=float(actual_usd),
                    saved_usd=0.0,
                    latency_ms=tot_ms,
                    ttft_ms=ttft_ms_val if ttft_ms_val is not None else tot_ms,
                    overhead_ms=timer.overhead_ms(),
                    status=stream_status,
                    guard_flags=guard_flags,
                    injection_score=inj_score,
                    pii_counts=pii_counts,
                    fallback_count=fb_count,
                    prompt_hash=prompt_h,
                    stream=True,
                    stage_ms=timer.rounded_stages(),
                )
                if stream_vault is not None:
                    stream_vault.clear()
                tenant_sem.release()

        return StreamingResponse(
            _stream_generator(),
            media_type="text/event-stream",
            headers=base_headers,
        )
    finally:
        if reserved:
            with contextlib.suppress(Exception):
                await rt.budget.reconcile(
                    tenant_id=ctx.tenant_id,
                    request_id=request_id,
                    actual_cost_usd=Decimal("0"),
                    policy=policy.limits,
                )
        if vault is not None:
            vault.clear()
        if release_sem_here:
            tenant_sem.release()


@router.post("/v1/embeddings", response_model=EmbeddingResponse)
async def embeddings(
    req: EmbeddingRequest,
    request: Request,
    ctx: AuthContext = Depends(require_tenant),
) -> Response:
    """OpenAI-compatible metered `/v1/embeddings` pass-through (with local CPU embedder)."""
    rt = _get_runtime(request)
    timer = StageTimer()
    request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:16]}")
    items = [req.input] if isinstance(req.input, str) else list(req.input)
    if not items or len(items) > 2048:
        return _openai_error(
            400,
            "Embedding input must contain between 1 and 2048 strings",
            err_type="invalid_request_error",
            code="invalid_embedding_input",
            headers={"x-sentinel-request-id": request_id},
        )
    tokens_in = sum(estimate_text_tokens(t) for t in items)

    rl = await rt.rate_limiter.check_and_consume(
        tenant_id=ctx.tenant_id,
        key_id=ctx.key_id,
        estimated_tokens=tokens_in,
        policy=ctx.policy.limits,
    )
    headers = {
        "x-sentinel-request-id": request_id,
        "x-sentinel-cache": "bypass",
        "x-sentinel-provider": "local-embedder",
        "x-sentinel-guard": "none",
        **rl.headers(),
    }
    if not rl.allowed:
        return _openai_error(
            429,
            "Rate limit exceeded on embeddings",
            err_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers=headers,
        )

    pin, pout = rt.price_book.get_rates("openai", "text-embedding-3-small")
    cost_bk = compute_cost_usd(
        tokens_in=tokens_in,
        tokens_out=0,
        input_per_mtok=pin,
        output_per_mtok=pout,
        estimated=True,
    )
    bdec = await rt.budget.reserve(
        tenant_id=ctx.tenant_id,
        request_id=request_id,
        worst_case_usd=cost_bk.total_cost_usd,
        policy=ctx.policy.limits,
    )
    if not bdec.allowed:
        headers["x-sentinel-guard"] = f"budget:{bdec.period}_exceeded"
        return _openai_error(
            402,
            f"Tenant {bdec.period} budget exceeded on embeddings",
            err_type="insufficient_quota",
            code="budget_exceeded",
            headers=headers,
        )

    data = [
        EmbeddingData(index=idx, embedding=[round(float(x), 6) for x in rt.cache.embedder.embed(t)])
        for idx, t in enumerate(items)
    ]
    await rt.budget.reconcile(
        tenant_id=ctx.tenant_id,
        request_id=request_id,
        actual_cost_usd=cost_bk.total_cost_usd,
        policy=ctx.policy.limits,
    )
    tot_ms = timer.total_ms()
    _record_and_emit(
        rt,
        request_id=request_id,
        ctx=ctx,
        alias=req.model,
        provider="local-embedder",
        model=req.model,
        experiment_id=None,
        variant=None,
        cache_status="bypass",
        cache_similarity=None,
        tokens_in=tokens_in,
        tokens_out=0,
        estimated=True,
        cost_usd=float(cost_bk.total_cost_usd),
        saved_usd=0.0,
        latency_ms=tot_ms,
        ttft_ms=tot_ms,
        overhead_ms=tot_ms,
        status="ok",
        guard_flags=[],
        injection_score=0.0,
        pii_counts={},
        fallback_count=0,
        prompt_hash=hashlib.sha256("|".join(items).encode()).hexdigest()[:32],
        stream=False,
        stage_ms=timer.rounded_stages(),
    )
    out = EmbeddingResponse(
        data=data,
        model=req.model,
        usage=UsageInfo(
            prompt_tokens=tokens_in,
            completion_tokens=0,
            total_tokens=tokens_in,
            estimated=True,
        ),
    )
    return JSONResponse(content=out.model_dump(mode="json"), headers=headers)


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models(
    request: Request,
    ctx: AuthContext = Depends(require_tenant),
) -> ModelListResponse:
    """List model aliases visible to the authenticated tenant (Section 5.1)."""
    cards = [
        ModelCard(
            id=alias,
            owned_by=f"sentinel:{ctx.tenant_name}",
            targets=[f"{t.provider}/{t.model}" for t in targets],
        )
        for alias, targets in sorted(ctx.policy.routing.aliases.items())
    ]
    return ModelListResponse(data=cards)


@router.get("/metrics")
async def metrics_endpoint(request: Request) -> Response:
    rt = _get_runtime(request)
    payload, ctype = rt.metrics.render_prometheus()
    return Response(content=payload, media_type=ctype)


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> Response:
    """Readiness probe checking drain flag, Postgres/SQLite, and Redis (Section 5.1 & 11.2)."""
    rt = _get_runtime(request)
    if rt.draining:
        return JSONResponse(
            status_code=503,
            content={"status": "draining", "inflight": rt.inflight_count},
        )
    db_ok = rt.store.ping()
    redis_ok = True
    if rt.redis is not None:
        try:
            await rt.redis.ping()
        except Exception:
            redis_ok = False
    healthy = db_ok and redis_ok
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "ready" if healthy else "not_ready",
            "checks": {"database": db_ok, "redis": redis_ok if rt.redis is not None else "local_mode"},
            "inflight": rt.inflight_count,
        },
    )


@router.get("/api/dashboard/summary")
async def dashboard_summary(request: Request) -> dict[str, Any]:
    """Privacy-safe telemetry summary powering the interactive dashboard & 5-min playground."""
    rt = _get_runtime(request)
    breakers = [
        {
            "provider": s.provider,
            "state": s.state,
            "error_rate": s.error_rate,
            "health_score": s.health_score,
            "ewma_latency_ms": s.ewma_latency_ms,
            "trips_total": s.trips_total,
        }
        for s in rt.breakers.all_snapshots()
    ]
    # Load persisted reports if present so reviewers can inspect measured benchmarks in the UI
    reports: dict[str, Any] = {}
    for label, rel in (
        ("redteam", "redteam/baselines/main.json"),
        ("benign", "bench/reports/benign_eval.json"),
        ("pii", "bench/reports/pii_eval.json"),
        ("cache", "bench/reports/cache_eval.json"),
        ("bench", "bench/reports/benchmark_results.json"),
        ("autoscale", "bench/reports/autoscaling_experiment.json"),
        ("experiments", "experiments/reports/ab_experiments.json"),
    ):
        p = rt.settings.resolve_path(rel)
        if p.exists():
            with contextlib.suppress(Exception):
                reports[label] = json.loads(p.read_text(encoding="utf-8"))

    agg_min = [
        {
            "window_start": r.window_start.isoformat(),
            "tenant_id": r.tenant_id,
            "provider": r.provider,
            "requests": r.requests,
            "cost_usd": round(r.cost_usd, 6),
            "saved_usd": round(r.saved_usd, 6),
            "hit_rate": round(r.hit_rate, 4),
            "latency_p50_ms": round(r.latency_p50_ms, 2),
            "latency_p95_ms": round(r.latency_p95_ms, 2),
            "error_rate": round(r.error_rate, 4),
        }
        for r in rt.store.fetch_agg_minute(limit=60)
    ]
    return {
        "totals": rt.metrics.totals_snapshot(),
        "cache_stats": rt.cache.stats(),
        "breakers": breakers,
        "classifier_loaded": rt.injection.classifier.loaded,
        "classifier_backend": rt.injection.classifier.backend_name,
        "inflight": rt.inflight_count,
        "recent_events": list(reversed(rt.events.recent_events[-50:])),
        "agg_minute": agg_min,
        "demo_key_hint": rt.settings.demo_api_key if (rt.settings.bootstrap_demo and rt.settings.env != "prod") else "",
        "reports": reports,
    }


@router.get("/", include_in_schema=False)
@router.get("/dashboard", include_in_schema=False)
async def dashboard_ui() -> Response:
    index = _STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index, media_type="text/html")
    return JSONResponse({"service": "sentinel-gateway", "docs": "/docs", "metrics": "/metrics"})
