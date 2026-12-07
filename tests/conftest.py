"""Shared pytest fixtures with isolated per-test SQLite DB and zero global leakage."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from sentinel.api.app import GatewayRuntime, create_app
from sentinel.config import Settings
from sentinel.providers.mock import MockConfig, MockProvider

ADMIN_KEY = "test-admin-secret-key"
DEMO_KEY = "sk-snt-test-demo-key-1234567890"


@pytest.fixture
async def gateway_bundle(tmp_path: Path) -> AsyncIterator[tuple[httpx.AsyncClient, GatewayRuntime]]:
    settings = Settings(
        env="test",
        admin_api_key=ADMIN_KEY,
        bootstrap_demo=True,
        demo_api_key=DEMO_KEY,
        database_url=f"sqlite:///{tmp_path / 'test_sentinel.db'}",
        redis_url="",
        kafka_enabled=False,
        event_spool_enabled=True,
        event_spool_path=str(tmp_path / "events.jsonl"),
        max_body_bytes=65_536,
        max_tokens_cap=512,
        timeout_connect_s=2.0,
        timeout_ttft_s=2.0,
        timeout_total_s=5.0,
        mock_latency_ms=1.0,
        mock_ttft_ms=1.0,
        mock_tokens_per_sec=1000.0,
    )
    primary = MockProvider("mock-primary", MockConfig(latency_ms=1.0, ttft_ms=1.0, tokens_per_sec=1000.0, chunk_words=1))
    fallback = MockProvider("mock-fallback", MockConfig(latency_ms=1.0, ttft_ms=1.0, tokens_per_sec=1000.0, chunk_words=1))
    private = MockProvider("mock-private", MockConfig(latency_ms=1.0, ttft_ms=1.0, tokens_per_sec=1000.0, chunk_words=1))
    app = create_app(
        settings,
        providers_override={
            "mock-primary": primary,
            "mock-fallback": fallback,
            "mock-private": private,
        },
    )
    rt: GatewayRuntime = app.state.runtime
    await rt.start()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client, rt
    await rt.shutdown()
