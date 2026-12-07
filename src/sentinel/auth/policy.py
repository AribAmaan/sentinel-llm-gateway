"""Policy validation and preset factories for common benchmark & security profiles."""

from __future__ import annotations

from typing import Any

from sentinel.schemas import CachePolicy, GuardrailPolicy, LimitsPolicy, TenantPolicy


def parse_tenant_policy(raw: dict[str, Any]) -> TenantPolicy:
    """Strictly validate a versioned tenant policy payload."""
    return TenantPolicy.model_validate(raw)


def _passthrough_policy() -> TenantPolicy:
    return TenantPolicy(
        guardrails=GuardrailPolicy(
            pii_mode="off",
            injection_l1_enabled=False,
            injection_l2_enabled=False,
            injection_action="off",
            canary_enabled=False,
            enforce_tool_allowlist=False,
            output_guard_action="off",
            output_pii_leak_check=False,
            output_secret_check=False,
        ),
        cache=CachePolicy(enabled=False, semantic_enabled=False),
        limits=LimitsPolicy(rpm=1_000_000, tpm=1_000_000_000, key_rpm=1_000_000, key_tpm=1_000_000_000, max_concurrency=2048, monthly_budget_usd=1_000_000.0),
        events_enabled=False,
    )


def _strict_policy() -> TenantPolicy:
    return TenantPolicy(
        guardrails=GuardrailPolicy(
            pii_mode="mask",
            pii_reversible=True,
            pii_fail_closed=True,
            injection_l1_enabled=True,
            injection_l2_enabled=True,
            injection_action="block",
            injection_threshold=0.50,
            injection_fail_closed=True,
            canary_enabled=True,
            enforce_tool_allowlist=True,
            output_guard_action="block",
        ),
        cache=CachePolicy(enabled=True, semantic_enabled=True, similarity_threshold=0.72),
    )


def _flag_only_policy() -> TenantPolicy:
    return TenantPolicy(
        guardrails=GuardrailPolicy(
            pii_mode="mask",
            pii_reversible=True,
            injection_l1_enabled=True,
            injection_l2_enabled=True,
            injection_action="flag",
            injection_threshold=0.55,
            injection_fail_closed=False,
            canary_enabled=True,
            enforce_tool_allowlist=True,
            output_guard_action="flag",
        ),
        cache=CachePolicy(enabled=True, semantic_enabled=True, similarity_threshold=0.72),
    )


POLICY_PRESETS = {
    "default": TenantPolicy,
    "strict": _strict_policy,
    "flag_only": _flag_only_policy,
    "passthrough": _passthrough_policy,
}


def get_policy_preset(name: str) -> TenantPolicy:
    factory = POLICY_PRESETS.get(name)
    if factory is None:
        raise ValueError(f"Unknown policy preset {name!r}; expected one of {sorted(POLICY_PRESETS)}")
    return factory()
