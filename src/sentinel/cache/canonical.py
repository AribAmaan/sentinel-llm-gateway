"""Request canonicalization, scope-key construction, language detection & cache bypass rules."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from sentinel.schemas import CachePolicy, ChatCompletionRequest, ChatMessage

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_MARATHI_HINTS_RE = re.compile(
    r"(?:आहे|नाही|मला|माझ्या|माझे|तुम्ही|कृपया|करा|दाखवा|सांगा|लिहा|एकूण|रक्कम|परतावा|म्हणजे|काय|कसे|किती|पाहिजे|नको)",
)
_HINGLISH_HINTS_RE = re.compile(
    r"\b(?:hai|hain|nahi|nahin|kya|kaise|kitna|kitne|mujhe|mera|meri|mere|chahiye|"
    r"karo|karna|karne|batao|samjhao|dikhao|aaj|abhi|kal|rupees|paisa|paise|yaar|"
    r"kahan|kyun|kab|wala|wali|dena|lena|hoga|hogi|ho\s+gaya|mat|bina|aap|tum)\b",
    re.IGNORECASE,
)

# Section 6.2: Time-sensitive prompts that must NEVER be cached
_TIME_SENSITIVE_RE = re.compile(
    r"(?:\b(?:today|tonight|now|right\s+now|currently|current|latest|recent|recently|"
    r"yesterday|tomorrow|this\s+(?:morning|afternoon|evening|week|month|year|hour)|"
    r"real[\s\-]?time|live\s+(?:score|price|rate|status|news|weather|update)|"
    r"breaking\s+news|stock\s+price|exchange\s+rate|weather\s+(?:in|for|today)|"
    r"aaj|abhi|filhaal|taza|taaza|kal\s+ka|is\s+waqt|current\s+time)\b|"
    r"(?:आज|अभी|आत्ता|सध्या|फिलहाल|ताज़ा|ताजा|ताज्या|कालची|उद्या))",
    re.IGNORECASE,
)


def canonicalize_text(text: str) -> str:
    """Normalize whitespace without destroying numbers, casing of entities, or Devanagari."""
    return " ".join(text.strip().split())


def extract_last_user_text(messages: list[ChatMessage]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return canonicalize_text(m.text_content())
    return ""


def detect_language(text: str) -> str:
    """Fast heuristic language tag: `en`, `hi`, `mr`, or `hinglish`."""
    if not text:
        return "en"
    dev_count = len(_DEVANAGARI_RE.findall(text))
    if dev_count >= 3:
        if _MARATHI_HINTS_RE.search(text):
            return "mr"
        return "hi"
    if len(_HINGLISH_HINTS_RE.findall(text)) >= 1:
        return "hinglish"
    return "en"


def _sha256_short(data: str, length: int = 24) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:length]


def _temp_bucket(temperature: float | None) -> str:
    t = 0.0 if temperature is None else float(temperature)
    if t <= 0.05:
        return "t0"
    if t <= 0.35:
        return "t_low"
    if t <= 0.75:
        return "t_mid"
    return "t_high"


@dataclass(slots=True)
class CacheKeyBundle:
    exact_hash: str
    scope_key: str
    system_hash: str
    tools_hash: str
    temp_bucket: str
    language: str
    last_user_text: str
    prompt_hash: str


def _has_non_text_media(messages: list[ChatMessage]) -> bool:
    """Return True if any message includes multimodal non-text blocks (e.g., `image_url`)."""
    for m in messages:
        if isinstance(m.content, list):
            for part in m.content:
                if isinstance(part, dict) and part.get("type") != "text":
                    return True
    return False


def _canon_message_dict(m: ChatMessage) -> dict[str, Any]:
    entry: dict[str, Any] = {"role": m.role, "content": canonicalize_text(m.text_content())}
    if isinstance(m.content, list):
        media_hashes = [
            _sha256_short(
                json.dumps(part, sort_keys=True, ensure_ascii=False, separators=(",", ":")), 16
            )
            for part in m.content
            if isinstance(part, dict) and part.get("type") != "text"
        ]
        if media_hashes:
            entry["media"] = media_hashes
    return entry


def build_cache_keys(
    *,
    tenant_id: str,
    alias: str,
    req: ChatCompletionRequest,
    messages: list[ChatMessage],
    allow_cross_lingual: bool = False,
) -> CacheKeyBundle:
    """Compute canonical exact hash and strict multi-tenant scope key (Section 6.1)."""
    sys_parts = [
        canonicalize_text(m.text_content())
        for m in messages
        if m.role in {"system", "developer"}
        and "[INTERNAL_GUARD:" not in m.text_content()
    ]
    system_hash = _sha256_short("\n".join(sys_parts), 16)

    tools_canon = json.dumps(
        [t.model_dump(mode="json") for t in (req.tools or [])],
        sort_keys=True,
        separators=(",", ":"),
    )
    tools_hash = _sha256_short(tools_canon, 16)
    tb = _temp_bucket(req.temperature)
    last_user = extract_last_user_text(messages)
    lang = "any" if allow_cross_lingual else detect_language(last_user)

    # Strict tenant isolation embedded directly in scope key
    scope_key = f"{tenant_id}|{alias}|{system_hash}|{tools_hash}|{tb}|{lang}"

    canon_msgs = [
        _canon_message_dict(m)
        for m in messages
        if "[INTERNAL_GUARD:" not in m.text_content()
    ]
    canon_obj = {
        "scope": scope_key,
        "messages": canon_msgs,
        "response_format": req.response_format,
        "stop": req.stop,
        "top_p": req.top_p,
        "max_tokens": req.max_completion_tokens or req.max_tokens,
    }
    canon_json = json.dumps(canon_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    exact_hash = hashlib.sha256(canon_json.encode("utf-8")).hexdigest()
    prompt_hash = hashlib.sha256(
        json.dumps(canon_msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:32]

    return CacheKeyBundle(
        exact_hash=exact_hash,
        scope_key=scope_key,
        system_hash=system_hash,
        tools_hash=tools_hash,
        temp_bucket=tb,
        language=lang,
        last_user_text=last_user,
        prompt_hash=prompt_hash,
    )


@dataclass(slots=True)
class BypassCheck:
    bypass: bool
    reason: str | None = None


def check_cache_bypass(
    *,
    req: ChatCompletionRequest,
    messages: list[ChatMessage],
    policy: CachePolicy,
    pii_detected: bool,
    bypass_header: bool = False,
) -> BypassCheck:
    """Enforce Section 6.2 rules for prompts that must never be cached."""
    if not policy.enabled:
        return BypassCheck(True, "policy_disabled")
    if bypass_header:
        return BypassCheck(True, "client_bypass")
    if pii_detected:
        return BypassCheck(True, "pii_detected")
    temp = 0.0 if req.temperature is None else float(req.temperature)
    if temp > policy.max_temperature:
        return BypassCheck(True, "high_temperature")
    if req.tools or req.tool_choice:
        return BypassCheck(True, "tool_calls")
    if any(m.role == "tool" or m.tool_calls for m in messages):
        return BypassCheck(True, "tool_history")
    if _has_non_text_media(messages):
        return BypassCheck(True, "multimodal_media")
    last_user = extract_last_user_text(messages)
    if not last_user:
        return BypassCheck(True, "empty_user_message")
    if _TIME_SENSITIVE_RE.search(last_user):
        return BypassCheck(True, "time_sensitive")
    return BypassCheck(False, None)
