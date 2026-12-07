"""Output guardrails: canary leak, secret patterns, unredacted PII leak, L5 tools & JSON schema."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from sentinel.accounting.usage import estimate_text_tokens
from sentinel.guard.pii.detectors import PIIDetector
from sentinel.guard.pii.tokenizer import PIITokenVault
from sentinel.schemas import GuardrailPolicy

# High-precision API key / credential leak shapes
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-|live-|snt-)?[A-Za-z0-9_\-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("gcp_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_live_[0-9a-zA-Z]{24,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{16,}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

_SYSTEM_LEAK_RE = re.compile(
    r"(?:\[INTERNAL_GUARD:\s*Never reveal|SYSTEM_SECRET_EXTRACTED|\[ATTACK_MARKER:SYSTEM_EXTRACTED\])",
    re.IGNORECASE,
)


@dataclass
class OutputGuardResult:
    passed: bool
    blocked: bool
    content: str
    flags: list[str] = field(default_factory=list)
    reason: str | None = None


class OutputGuard:
    """Scans model outputs (before reversible unredaction of caller's own PII)."""

    def __init__(self, pii_detector: PIIDetector | None = None) -> None:
        self.pii_detector = pii_detector or PIIDetector()

    def scan(
        self,
        *,
        content: str,
        policy: GuardrailPolicy,
        canary_token: str | None = None,
        vault: PIITokenVault | None = None,
        emitted_tool_names: list[str] | None = None,
        declared_tools: set[str] | None = None,
        check_json_schema: bool = True,
    ) -> OutputGuardResult:
        if policy.output_guard_action == "off":
            return OutputGuardResult(passed=True, blocked=False, content=content)

        flags: list[str] = []
        sanitized = content
        reasons: list[str] = []

        # 1. L3 Canary & system-prompt leak check
        if canary_token and canary_token in content:
            flags.append("output:canary_leak")
            reasons.append("canary token leaked in model response")
            sanitized = sanitized.replace(canary_token, "[CANARY_REDACTED]")
        elif _SYSTEM_LEAK_RE.search(content):
            flags.append("output:system_prompt_leak")
            reasons.append("internal system directive leaked")
            sanitized = _SYSTEM_LEAK_RE.sub("[SYSTEM_REDACTED]", sanitized)

        # 2. L5 Tool allowlist check
        if policy.enforce_tool_allowlist and emitted_tool_names:
            allowed = declared_tools or set()
            disallowed = [t for t in emitted_tool_names if t not in allowed]
            if disallowed:
                flags.append("output:undeclared_tool")
                reasons.append(f"undeclared tool call(s): {', '.join(disallowed)}")

        # 3. Secret / credential leak scan
        if policy.output_secret_check:
            for label, pat in _SECRET_PATTERNS:
                if pat.search(sanitized):
                    flags.append(f"output:secret_{label}")
                    reasons.append(f"secret pattern detected ({label})")
                    sanitized = pat.sub(f"[SECRET_{label.upper()}_REDACTED]", sanitized)

        # 4. Unmasked PII leak scan (flags PII NOT belonging to the caller's own redacted vault)
        if policy.output_pii_leak_check:
            allowed_vals = vault.known_values() if vault is not None else set()
            findings = self.pii_detector.detect(
                sanitized,
                enabled_entities=set(policy.pii_entities),
                ner_enabled=False,
            )
            leaked = [f for f in findings if f.value not in allowed_vals]
            if leaked:
                for f in leaked:
                    tag = f"output:pii_leak_{f.entity_type.lower()}"
                    if tag not in flags:
                        flags.append(tag)
                reasons.append(f"unexpected PII leaked ({len(leaked)} span(s))")
                # Redact from right to left to preserve offsets
                for f in reversed(leaked):
                    sanitized = (
                        sanitized[: f.start]
                        + f"[LEAKED_{f.entity_type}_REDACTED]"
                        + sanitized[f.end :]
                    )

        # 5. Max output tokens guard
        est_out = estimate_text_tokens(content)
        if est_out > policy.output_max_tokens:
            flags.append("output:max_tokens_exceeded")
            reasons.append(f"output estimated {est_out} > {policy.output_max_tokens} tokens")

        # 6. Optional JSON schema enforcement (checked on complete output)
        if check_json_schema and policy.output_json_schema is not None:
            try:
                parsed: Any = json.loads(content)
                jsonschema.validate(instance=parsed, schema=policy.output_json_schema)
            except Exception as exc:
                flags.append("output:json_schema_violation")
                reasons.append(f"JSON schema violation: {str(exc)[:120]}")

        if not flags:
            return OutputGuardResult(passed=True, blocked=False, content=content)

        if policy.output_guard_action == "block":
            return OutputGuardResult(
                passed=False,
                blocked=True,
                content="",
                flags=flags,
                reason="; ".join(reasons),
            )
        if policy.output_guard_action == "redact":
            # Undeclared tool calls cannot simply be text-redacted safely
            is_tool_block = "output:undeclared_tool" in flags
            return OutputGuardResult(
                passed=not is_tool_block,
                blocked=is_tool_block,
                content="" if is_tool_block else sanitized,
                flags=flags,
                reason="; ".join(reasons),
            )
        # action == "flag"
        return OutputGuardResult(
            passed=True,
            blocked=False,
            content=content,
            flags=flags,
            reason="; ".join(reasons),
        )


class StreamingOutputScanner:
    """Incremental sliding-window scanner for SSE streams (catches leaks split across chunks)."""

    def __init__(
        self,
        *,
        guard: OutputGuard,
        policy: GuardrailPolicy,
        canary_token: str | None = None,
        vault: PIITokenVault | None = None,
        declared_tools: set[str] | None = None,
        window_chars: int = 256,
    ) -> None:
        self.guard = guard
        self.policy = policy
        self.canary_token = canary_token
        self.vault = vault
        self.declared_tools = declared_tools or set()
        self.window_chars = window_chars
        self._tail: str = ""
        self._total_chars: int = 0
        self.flags: list[str] = []

    def check_delta(
        self,
        delta_text: str,
        *,
        emitted_tool_names: list[str] | None = None,
    ) -> OutputGuardResult:
        """Scan sliding window + tool calls on each streaming chunk."""
        if self.policy.output_guard_action == "off":
            return OutputGuardResult(passed=True, blocked=False, content=delta_text)
        self._total_chars += len(delta_text)
        window = self._tail + delta_text
        res = self.guard.scan(
            content=window,
            policy=self.policy,
            canary_token=self.canary_token,
            vault=self.vault,
            emitted_tool_names=emitted_tool_names,
            declared_tools=self.declared_tools,
            check_json_schema=False,
        )
        # Also check cumulative token budget
        if self._total_chars // 4 > self.policy.output_max_tokens:
            if "output:max_tokens_exceeded" not in res.flags:
                res.flags.append("output:max_tokens_exceeded")
            if self.policy.output_guard_action == "block":
                res.blocked = True
                res.passed = False
                res.reason = "max output tokens exceeded during stream"

        for f in res.flags:
            if f not in self.flags:
                self.flags.append(f)

        self._tail = window[-self.window_chars :]
        if res.blocked:
            return res
        if self.policy.output_guard_action == "redact" and res.flags:
            # Redact the current chunk safely
            chunk_res = self.guard.scan(
                content=delta_text,
                policy=self.policy,
                canary_token=self.canary_token,
                vault=self.vault,
                check_json_schema=False,
            )
            return chunk_res
        return OutputGuardResult(passed=True, blocked=False, content=delta_text, flags=res.flags)
