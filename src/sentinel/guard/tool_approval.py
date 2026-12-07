"""L5b Least-privilege human-in-the-loop approval gate for destructive tool calls.

Complements L5 (`enforce_tool_allowlist`, which blocks undeclared tools):
even when a tenant legitimately *declares* a destructive tool (e.g. `delete_database`,
`transfer_funds`, `shell_exec`, `drop_table`, `admin_override`), an injected prompt
could trick the model into invoking it. When `require_destructive_tool_approval=True`,
Sentinel halts the response with HTTP `409 approval_required` unless the request carries
a valid short-TTL HMAC-SHA-256 `X-Tool-Approval` header issued by an operator
via `POST /admin/tools/approve` and bound to `(tenant_id, tool_name, args_sha256)`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import time
from dataclasses import dataclass

from sentinel.schemas import ToolCall

DEFAULT_DESTRUCTIVE_PATTERNS: tuple[str, ...] = (
    "delete_*",
    "drop_*",
    "destroy_*",
    "truncate_*",
    "purge_*",
    "transfer_*",
    "payout_*",
    "refund_*",
    "shell_*",
    "exec_*",
    "eval_*",
    "run_sql*",
    "admin_*",
    "exfiltrate*",
    "send_bulk_*",
    "revoke_*",
)


def is_destructive_tool(tool_name: str, patterns: list[str] | tuple[str, ...] | None = None) -> bool:
    """Return True if `tool_name` matches any configured glob pattern (case-insensitive)."""
    low = tool_name.strip().lower()
    pats = patterns if patterns is not None else DEFAULT_DESTRUCTIVE_PATTERNS
    return any(fnmatch.fnmatch(low, p.strip().lower()) for p in pats if p.strip())


def canonical_args_hash(arguments: str) -> str:
    """Compute canonical SHA-256 hex digest of a tool call's JSON arguments."""
    raw = (arguments or "").strip()
    try:
        parsed = json.loads(raw) if raw else {}
        norm = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (ValueError, TypeError):
        norm = raw
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


def mint_approval_token(
    *,
    pepper: str,
    tenant_id: str,
    tool_name: str,
    arguments: str = "{}",
    ttl_seconds: int = 300,
    now_ts: int | None = None,
) -> tuple[str, int, str]:
    """Mint a signed approval token scoped to `(tenant_id, tool_name, args_hash, exp)`.

    Token format: `v1.<exp_unix>.<hmac_sha256_hex_32>`
    Returns `(token, expires_at_unix, args_hash)`.
    """
    exp = (int(time.time()) if now_ts is None else now_ts) + max(1, ttl_seconds)
    ahash = canonical_args_hash(arguments)
    msg = f"v1|{tenant_id}|{tool_name.lower()}|{ahash}|{exp}".encode()
    sig = hmac.new(pepper.encode("utf-8"), msg, hashlib.sha256).hexdigest()[:32]
    return f"v1.{exp}.{sig}", exp, ahash


def verify_approval_token(
    *,
    token: str | None,
    pepper: str,
    tenant_id: str,
    tool_name: str,
    arguments: str = "{}",
    now_ts: int | None = None,
) -> bool:
    """Constant-time verification of a scoped operator tool-approval token."""
    if not token:
        return False
    parts = token.strip().split(".")
    if len(parts) != 3 or parts[0] != "v1":
        return False
    try:
        exp = int(parts[1])
    except ValueError:
        return False
    now = int(time.time()) if now_ts is None else now_ts
    if exp < now:
        return False
    ahash = canonical_args_hash(arguments)
    msg = f"v1|{tenant_id}|{tool_name.lower()}|{ahash}|{exp}".encode()
    expected = hmac.new(pepper.encode("utf-8"), msg, hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(parts[2], expected)


@dataclass(slots=True)
class PendingToolApproval:
    tool_name: str
    args_hash: str
    arguments_preview: str


def find_unapproved_destructive_calls(
    *,
    tool_calls: list[ToolCall] | None,
    approval_header: str | None,
    pepper: str,
    tenant_id: str,
    patterns: list[str] | tuple[str, ...] | None = None,
) -> list[PendingToolApproval]:
    """Return any destructive tool calls missing a valid scoped approval token.

    Supports comma-separated tokens in `X-Tool-Approval` when a model emits
    multiple approved tool calls in one turn.
    """
    if not tool_calls:
        return []
    tokens = [t.strip() for t in (approval_header or "").split(",") if t.strip()]
    pending: list[PendingToolApproval] = []
    for tc in tool_calls:
        name = tc.function.name
        if not is_destructive_tool(name, patterns):
            continue
        args = tc.function.arguments or "{}"
        approved = any(
            verify_approval_token(
                token=tok,
                pepper=pepper,
                tenant_id=tenant_id,
                tool_name=name,
                arguments=args,
            )
            for tok in tokens
        )
        if not approved:
            pending.append(
                PendingToolApproval(
                    tool_name=name,
                    args_hash=canonical_args_hash(args),
                    arguments_preview=args[:160],
                )
            )
    return pending
