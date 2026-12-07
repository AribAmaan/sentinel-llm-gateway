"""Token usage extraction and lightweight multilingual fallback token estimator."""

from __future__ import annotations

import math
from typing import Any

from sentinel.schemas import ChatMessage, UsageInfo


def estimate_text_tokens(text: str) -> int:
    """Fast deterministic token estimator handling Latin + Indic/Devanagari scripts.

    Devanagari UTF-8 words tokenize into ~1.8-2.5 subwords per word / ~2 chars per token on
    standard BPE vocabularies, whereas English averages ~4 chars per token.
    """
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    est = (ascii_chars / 4.0) + (non_ascii / 1.8)
    return max(1, int(math.ceil(est)))


def estimate_messages_tokens(messages: list[ChatMessage]) -> int:
    """Estimate prompt token count including chat framing overhead (~4 tokens/message)."""
    total = 3  # reply priming
    for m in messages:
        total += 4 + estimate_text_tokens(m.text_content())
        if m.name:
            total += estimate_text_tokens(m.name)
    return max(1, total)


def extract_openai_usage(
    raw_usage: dict[str, Any] | None,
    *,
    fallback_prompt_tokens: int,
    fallback_completion_tokens: int,
) -> UsageInfo:
    """Extract provider-reported usage, or fall back to estimation with `estimated=True`."""
    if isinstance(raw_usage, dict) and (
        "prompt_tokens" in raw_usage or "completion_tokens" in raw_usage
    ):
        tin = int(raw_usage.get("prompt_tokens", fallback_prompt_tokens))
        tout = int(raw_usage.get("completion_tokens", fallback_completion_tokens))
        ttot = int(raw_usage.get("total_tokens", tin + tout))
        return UsageInfo(
            prompt_tokens=max(0, tin),
            completion_tokens=max(0, tout),
            total_tokens=max(0, ttot),
            estimated=False,
        )
    tin = max(0, fallback_prompt_tokens)
    tout = max(0, fallback_completion_tokens)
    return UsageInfo(
        prompt_tokens=tin,
        completion_tokens=tout,
        total_tokens=tin + tout,
        estimated=True,
    )
