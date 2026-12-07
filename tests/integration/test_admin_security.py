"""Security threat-model verification tests covering EVERY row of Section 17."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from sqlalchemy import select

from sentinel.api.app import GatewayRuntime
from sentinel.db.models import ApiKeyRow
from sentinel.providers.base import SSRFViolationError, validate_provider_url
from sentinel.schemas import TenantPolicy
from tests.conftest import ADMIN_KEY, DEMO_KEY


@pytest.mark.asyncio
async def test_threat_01_stolen_api_key_hashed_storage_and_revoke(
    gateway_bundle: tuple[httpx.AsyncClient, GatewayRuntime],
) -> None:
    client, rt = gateway_bundle
    r_ten = await client.post(
        "/admin/tenants",
        headers={"X-Admin-Key": ADMIN_KEY},
        json={"name": "sec-tenant", "monthly_budget_usd": 10.0},
    )
    tid = r_ten.json()["id"]
    r_key = await client.post(
        "/admin/keys",
        headers={"X-Admin-Key": ADMIN_KEY},
        json={"tenant_id": tid},
    )
    assert r_key.status_code == 201
    key_id = r_key.json()["id"]
    raw_key = r_key.json()["api_key"]

    # Plaintext key MUST NOT appear anywhere in api_keys table
    with rt.store.session() as s:
        row = s.scalar(select(ApiKeyRow).where(ApiKeyRow.id == key_id))
        assert row is not None
        assert row.key_hash != raw_key and raw_key not in row.key_hash and raw_key not in row.key_prefix

    # Key works before revocation
    ok = await client.get("/v1/models", headers={"Authorization": f"Bearer {raw_key}"})
    assert ok.status_code == 200

    # Revoke -> immediately rejected (401)
    rev = await client.delete(f"/admin/keys/{key_id}", headers={"X-Admin-Key": ADMIN_KEY})
    assert rev.status_code == 200 and rev.json()["revoked_at"] is not None
    denied = await client.get("/v1/models", headers={"Authorization": f"Bearer {raw_key}"})
    assert denied.status_code == 401


@pytest.mark.asyncio
async def test_threat_02_cross_tenant_cache_isolation(
    gateway_bundle: tuple[httpx.AsyncClient, GatewayRuntime],
) -> None:
    client, _ = gateway_bundle
    keys = []
    for name in ("iso-a", "iso-b"):
        t = (await client.post("/admin/tenants", headers={"X-Admin-Key": ADMIN_KEY}, json={"name": name})).json()
        k = (await client.post("/admin/keys", headers={"X-Admin-Key": ADMIN_KEY}, json={"tenant_id": t["id"]})).json()
        keys.append(k["api_key"])

    payload = {"model": "fast", "temperature": 0.0, "messages": [{"role": "user", "content": "Confidential pricing rules for enterprise"}]}
    r1 = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {keys[0]}"}, json=payload)
    assert r1.headers["x-sentinel-cache"] == "miss"
    r1_again = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {keys[0]}"}, json=payload)
    assert r1_again.headers["x-sentinel-cache"] == "hit"
    # Tenant B MUST get a miss, never Tenant A's cached response!
    r2 = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {keys[1]}"}, json=payload)
    assert r2.headers["x-sentinel-cache"] == "miss"


def test_threat_03_ssrf_provider_base_url_allowlist() -> None:
    allowed = {"api.openai.com", "localhost"}
    assert validate_provider_url("https://api.openai.com/v1/", allowed) == "https://api.openai.com/v1"
    for bad in (
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5:8080/v1",
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/_INFO",
        "https://evil.attacker.invalid/v1",
        "https://user:pass@api.openai.com/v1",
    ):
        with pytest.raises(SSRFViolationError):
            validate_provider_url(bad, allowed)


@pytest.mark.asyncio
async def test_threat_04_log_and_event_spool_scrubbing(
    gateway_bundle: tuple[httpx.AsyncClient, GatewayRuntime],
) -> None:
    client, rt = gateway_bundle
    secret_phone = "9876543210"
    secret_pan = "ABCDE1234F"
    secret_aadhaar = "2341 2341 2346"
    r = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {DEMO_KEY}"},
        json={
            "model": "fast",
            "messages": [{"role": "user", "content": f"KYC phone +91 {secret_phone} PAN {secret_pan} Aadhaar {secret_aadhaar}"}],
        },
    )
    assert r.status_code == 200
    assert r.headers["x-sentinel-cache"] == "bypass"  # PII never cached!
    await rt.events.flush_now()
    spool = Path(rt.settings.event_spool_path).read_text(encoding="utf-8")
    for raw in (secret_phone, secret_pan, secret_aadhaar, "KYC phone"):
        assert raw not in spool


@pytest.mark.asyncio
async def test_threat_06_oversized_payload_rejected_413(
    gateway_bundle: tuple[httpx.AsyncClient, GatewayRuntime],
) -> None:
    client, _ = gateway_bundle
    huge = "x" * 80_000  # > fixture max_body_bytes (65_536)
    r = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {DEMO_KEY}"},
        json={"model": "fast", "messages": [{"role": "user", "content": huge}]},
    )
    assert r.status_code == 413


@pytest.mark.asyncio
async def test_threat_07_header_spoofing_stripped(
    gateway_bundle: tuple[httpx.AsyncClient, GatewayRuntime],
) -> None:
    client, _ = gateway_bundle
    r = await client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {DEMO_KEY}",
            "x-sentinel-request-id": "spoofed-id-123",
            "x-sentinel-cache": "hit",
            "x-sentinel-guard": "bypassed",
        },
        json={"model": "fast", "messages": [{"role": "user", "content": "Hello clean request"}]},
    )
    assert r.status_code == 200
    assert r.headers["x-sentinel-request-id"] != "spoofed-id-123"
    assert r.headers["x-sentinel-request-id"].startswith("req_")
    assert r.headers["x-sentinel-cache"] == "miss"


@pytest.mark.asyncio
async def test_threat_08_admin_api_requires_separate_admin_key(
    gateway_bundle: tuple[httpx.AsyncClient, GatewayRuntime],
) -> None:
    client, _ = gateway_bundle
    # Tenant Bearer key must NOT authorize admin endpoints
    assert (await client.get("/admin/tenants")).status_code == 401
    assert (await client.get("/admin/tenants", headers={"X-Admin-Key": DEMO_KEY})).status_code == 401
    assert (await client.get("/admin/tenants", headers={"X-Admin-Key": ADMIN_KEY})).status_code == 200

    # Policy JSON schema strictly rejects unknown fields
    pol_bad = TenantPolicy().model_dump(mode="json")
    pol_bad["unexpected_field"] = True
    r_bad = await client.post(
        "/admin/tenants",
        headers={"X-Admin-Key": ADMIN_KEY},
        json={"name": "bad-pol", "policy": pol_bad},
    )
    assert r_bad.status_code == 422
