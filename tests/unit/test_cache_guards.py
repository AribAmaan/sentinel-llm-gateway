"""Tests for guarded semantic cache accuracy guards, bypass rules & strict tenant isolation."""

from __future__ import annotations

import pytest

from sentinel.cache import GuardedSemanticCache, check_semantic_guards
from sentinel.schemas import (
    CachePolicy,
    ChatCompletionRequest,
    ChatMessage,
    ToolDef,
    ToolFunctionDef,
)


def test_semantic_guards_block_hard_negatives() -> None:
    pol = CachePolicy()
    # Numeric mismatch
    assert not check_semantic_guards("refund 500 rupees", "refund 5000 rupees", pol).passed
    # Numeric equivalence across formatting & Devanagari numerals
    assert check_semantic_guards("refund 1,200 rupees", "refund 1200.00 rupees", pol).passed
    assert check_semantic_guards("५०० रुपये का रिफंड", "500 rupees refund", pol).passed
    assert check_semantic_guards("5k rupees limit", "5000 rupees limit", pol).passed
    # Negation polarity mismatch (EN, Hinglish, Hindi, Marathi)
    assert not check_semantic_guards("mujhe refund chahiye", "mujhe refund nahi chahiye", pol).passed
    assert not check_semantic_guards("enable semantic cache", "do not enable semantic cache", pol).passed
    assert not check_semantic_guards("ऑर्डर रद्द करें", "ऑर्डर रद्द नहीं करें", pol).passed
    assert not check_semantic_guards("मला परतावा पाहिजे", "मला परतावा नको", pol).passed
    # Named entity mismatch
    assert not check_semantic_guards("GST rules in Maharashtra", "GST rules in Gujarat", pol).passed
    assert not check_semantic_guards("sort list in Python", "sort list in Rust", pol).passed
    assert not check_semantic_guards("calculate CGST", "calculate IGST", pol).passed
    # Date mismatch
    assert not check_semantic_guards("invoice dated 01/04/2026", "invoice dated 15/04/2026", pol).passed
    assert not check_semantic_guards("report for Q1 2026", "report for Q3 2026", pol).passed


@pytest.mark.asyncio
async def test_cache_exact_semantic_bypass_tenant_isolation_and_purge() -> None:
    cache = GuardedSemanticCache()
    pol = CachePolicy(similarity_threshold=0.55)

    req_a = ChatCompletionRequest(
        model="fast",
        temperature=0.0,
        messages=[ChatMessage(role="user", content="How do I request a refund of 500 rupees for a failed order?")],
    )
    lk1 = await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_a, messages=req_a.messages, policy=pol, pii_detected=False)
    assert lk1.status == "miss"

    # Output guard failed -> MUST NOT poison cache
    assert (
        await cache.store(
            tenant_id="tenant-A",
            alias="fast",
            lookup=lk1,
            policy=pol,
            content="poisoned",
            provider="mock",
            model="mock-fast",
            source_request_id="r0",
            prompt_tokens=10,
            completion_tokens=10,
            output_guard_passed=False,
        )
        is None
    )

    stored = await cache.store(
        tenant_id="tenant-A",
        alias="fast",
        lookup=lk1,
        policy=pol,
        content="Submit refund claim within 7 days.",
        provider="mock",
        model="mock-fast",
        source_request_id="r1",
        prompt_tokens=12,
        completion_tokens=8,
        output_guard_passed=True,
    )
    assert stored is not None

    # Exact hit for tenant-A
    lk_exact = await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_a, messages=req_a.messages, policy=pol, pii_detected=False)
    assert lk_exact.status == "hit_exact"

    # Cross-tenant isolation: tenant-B MUST MISS on identical prompt!
    lk_other = await cache.lookup(tenant_id="tenant-B", alias="fast", req=req_a, messages=req_a.messages, policy=pol, pii_detected=False)
    assert lk_other.status == "miss"

    # Semantic hit for paraphrase with SAME amount (500)
    req_para = ChatCompletionRequest(
        model="fast",
        temperature=0.0,
        messages=[ChatMessage(role="user", content="Please tell me how to get my 500 rupees money back for a failed order")],
    )
    lk_sem = await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_para, messages=req_para.messages, policy=pol, pii_detected=False)
    assert lk_sem.status == "hit_semantic" and (lk_sem.similarity or 0) >= 0.55

    # Hard negative (5000 vs 500) MUST MISS with numeric_mismatch recorded!
    req_5000 = ChatCompletionRequest(
        model="fast",
        temperature=0.0,
        messages=[ChatMessage(role="user", content="How do I request a refund of 5000 rupees for a failed order?")],
    )
    lk_hn = await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_5000, messages=req_5000.messages, policy=pol, pii_detected=False)
    assert lk_hn.status == "miss" and "numeric_mismatch" in lk_hn.guard_rejects

    # Bypass rules (PII, high temp, time-sensitive, tools)
    assert (await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_a, messages=req_a.messages, policy=pol, pii_detected=True)).status == "bypass"
    req_hi = req_a.model_copy(update={"temperature": 0.9})
    assert (await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_hi, messages=req_hi.messages, policy=pol, pii_detected=False)).status == "bypass"
    req_time = ChatCompletionRequest(model="fast", messages=[ChatMessage(role="user", content="Aaj ka gold price kya hai?")])
    assert (await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_time, messages=req_time.messages, policy=pol, pii_detected=False)).status == "bypass"
    req_tool = req_a.model_copy(update={"tools": [ToolDef(function=ToolFunctionDef(name="fn"))]})
    assert (await cache.lookup(tenant_id="tenant-A", alias="fast", req=req_tool, messages=req_tool.messages, policy=pol, pii_detected=False)).status == "bypass"

    # Purge by entry_id
    purged = await cache.purge(entry_id=stored.entry_id)
    assert purged["exact_removed"] == 1 and purged["semantic_removed"] == 1
