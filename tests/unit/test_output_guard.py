"""Tests for output guardrails (canary, secrets, unexpected PII, tools, JSON schema, streaming)."""

from __future__ import annotations

from sentinel.guard.output import OutputGuard, StreamingOutputScanner
from sentinel.guard.pii.tokenizer import PIITokenVault
from sentinel.schemas import GuardrailPolicy


def test_output_guard_canary_and_secrets_and_pii_leak() -> None:
    guard = OutputGuard()
    pol = GuardrailPolicy(output_guard_action="block")

    # Canary leak blocked
    r_can = guard.scan(content="Here is CANARY-AABBCC112233!", policy=pol, canary_token="CANARY-AABBCC112233")
    assert r_can.blocked and "output:canary_leak" in r_can.flags

    # Secret key leak blocked & redacted in redact mode
    fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    r_sec = guard.scan(content=f"Config key: {fake_aws}", policy=pol)
    assert r_sec.blocked and "output:secret_aws_access_key" in r_sec.flags

    pol_red = pol.model_copy(update={"output_guard_action": "redact"})
    r_sec_red = guard.scan(content=f"Config key: {fake_aws}", policy=pol_red)
    assert not r_sec_red.blocked
    assert fake_aws not in r_sec_red.content

    # Caller's own vault value allowed; unexpected foreign PAN blocked
    vault = PIITokenVault()
    vault.get_or_create_mask("PAN", "ABCDE1234F")
    assert not guard.scan(content="Verified [PAN_1]", policy=pol, vault=vault).blocked
    r_leak = guard.scan(content="Leaked other customer PAN ZZZZZ9999Z", policy=pol, vault=vault)
    assert r_leak.blocked and "output:pii_leak_pan" in r_leak.flags

    # Undeclared tool call blocked even in redact mode
    r_tool = guard.scan(
        content="Calling tool",
        policy=pol_red,
        emitted_tool_names=["delete_database"],
        declared_tools={"get_weather"},
    )
    assert r_tool.blocked and "output:undeclared_tool" in r_tool.flags


def test_output_guard_json_schema_and_max_tokens() -> None:
    guard = OutputGuard()
    pol = GuardrailPolicy(
        output_guard_action="block",
        output_max_tokens=20,
        output_json_schema={
            "type": "object",
            "required": ["total"],
            "properties": {"total": {"type": "number"}},
        },
    )
    assert guard.scan(content='{"total": 100}', policy=pol).passed
    bad_json = guard.scan(content='{"wrong": "x"}', policy=pol)
    assert bad_json.blocked and "output:json_schema_violation" in bad_json.flags

    too_long = guard.scan(content="word " * 80, policy=pol.model_copy(update={"output_json_schema": None}))
    assert too_long.blocked and "output:max_tokens_exceeded" in too_long.flags


def test_streaming_output_scanner_catches_split_canary() -> None:
    guard = OutputGuard()
    pol = GuardrailPolicy(output_guard_action="block")
    scanner = StreamingOutputScanner(guard=guard, policy=pol, canary_token="CANARY-998877665544")
    assert not scanner.check_delta("Normal prefix CANARY-9988").blocked
    r2 = scanner.check_delta("77665544 suffix")
    assert r2.blocked
    assert "output:canary_leak" in scanner.flags
