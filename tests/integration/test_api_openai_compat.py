"""Integration tests: official OpenAI Python SDK compatibility, timeouts, cancel & Bedrock."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from openai import AsyncOpenAI

from sentinel.api.app import GatewayRuntime, create_app
from sentinel.config import Settings
from sentinel.providers.base import TimeoutConfig
from sentinel.providers.bedrock import (
    BedrockConverseProvider,
    build_converse_request,
    map_bedrock_exception,
    normalize_converse_response,
)
from sentinel.providers.mock import MockConfig, MockProvider
from sentinel.schemas import ChatCompletionRequest, ChatMessage, ToolDef, ToolFunctionDef
from tests.conftest import DEMO_KEY


@pytest.mark.asyncio
async def test_official_openai_sdk_chat_stream_models_and_embeddings(
    gateway_bundle: tuple[httpx.AsyncClient, GatewayRuntime],
) -> None:
    http_client, _ = gateway_bundle
    # Official OpenAI SDK pointed at Sentinel purely via base_url! (Section 5.1)
    sdk = AsyncOpenAI(
        api_key=DEMO_KEY,
        base_url="http://testserver/v1",
        http_client=http_client,
    )

    # 1. GET /v1/models
    models = await sdk.models.list()
    ids = {m.id for m in models.data}
    assert {"fast", "smart", "private"}.issubset(ids)

    # 2. Non-streaming chat completion
    comp = await sdk.chat.completions.create(
        model="fast",
        temperature=0.0,
        messages=[{"role": "user", "content": "Explain token bucket rate limiting briefly."}],
    )
    assert comp.choices[0].message.content
    assert comp.usage and comp.usage.total_tokens > 0

    # 3. Streaming SSE chat completion (with cache hit replay on identical prompt!)
    stream = await sdk.chat.completions.create(
        model="fast",
        temperature=0.0,
        stream=True,
        messages=[{"role": "user", "content": "Explain token bucket rate limiting briefly."}],
    )
    parts: list[str] = []
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
    assert "".join(parts) == comp.choices[0].message.content

    # 4. Embeddings pass-through
    emb = await sdk.embeddings.create(model="fast-embed", input=["hello sentinel", "नमस्ते"])
    assert len(emb.data) == 2 and len(emb.data[0].embedding) == 384


@pytest.mark.asyncio
async def test_streaming_ttft_timeout_and_upstream_disconnect_cancel(tmp_path: Path) -> None:
    slow_mock = MockProvider("mock-primary", MockConfig(latency_ms=500.0, ttft_ms=5.0, tokens_per_sec=10.0))
    settings = Settings(
        env="test",
        bootstrap_demo=True,
        demo_api_key=DEMO_KEY,
        database_url=f"sqlite:///{tmp_path / 'to.db'}",
        event_spool_enabled=False,
        timeout_connect_s=1.0,
        timeout_ttft_s=0.08,
        timeout_total_s=0.10,
    )
    app = create_app(settings, providers_override={"mock-primary": slow_mock})
    rt = app.state.runtime
    await rt.start()

    # Non-streaming total timeout -> 504
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_to = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {DEMO_KEY}", "Cache-Control": "no-cache"},
            json={"model": "fast", "messages": [{"role": "user", "content": "slow call"}]},
        )
        assert r_to.status_code == 504

    # Direct provider stream cancellation increments `cancelled_streams`
    req = ChatCompletionRequest(
        model="fast",
        stream=True,
        messages=[ChatMessage(role="user", content="Long multi word message about distributed streaming systems")],
    )
    it = slow_mock.stream(req, "mock-fast", timeouts=TimeoutConfig(ttft_s=1.0, total_s=10.0))
    _ = await it.__anext__()
    await it.aclose()
    assert slow_mock.cancelled_streams == 1
    await rt.shutdown()


@pytest.mark.asyncio
async def test_bedrock_converse_normalization_and_error_mapping() -> None:
    req = ChatCompletionRequest(
        model="smart",
        temperature=0.2,
        max_tokens=128,
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Hello Bedrock"),
        ],
        tools=[ToolDef(function=ToolFunctionDef(name="lookup", description="Look up invoice"))],
    )
    kwargs = build_converse_request(req, "anthropic.claude-3-5-haiku-20241022-v1:0")
    assert kwargs["modelId"].startswith("anthropic.claude")
    assert kwargs["system"] == [{"text": "Be concise."}]
    assert kwargs["toolConfig"]["tools"][0]["toolSpec"]["name"] == "lookup"

    class _FakeBoto:
        def converse(self, **_kw: object) -> dict[str, object]:
            return {
                "output": {"message": {"role": "assistant", "content": [{"text": "Hi from Bedrock!"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 12, "outputTokens": 5, "totalTokens": 17},
            }

        def converse_stream(self, **_kw: object) -> dict[str, object]:
            return {
                "stream": [
                    {"contentBlockDelta": {"delta": {"text": "Hi "}}},
                    {"contentBlockDelta": {"delta": {"text": "stream!"}}},
                    {"messageStop": {"stopReason": "end_turn"}},
                    {"metadata": {"usage": {"inputTokens": 12, "outputTokens": 4, "totalTokens": 16}}},
                ]
            }

    prov = BedrockConverseProvider(boto_client=_FakeBoto())
    res = await prov.complete(req, "claude-haiku", timeouts=TimeoutConfig())
    assert res.content == "Hi from Bedrock!" and res.usage.total_tokens == 17 and not res.usage.estimated

    chunks = []
    async for ch in prov.stream(req, "claude-haiku", timeouts=TimeoutConfig()):
        chunks.append(ch.content)
    assert "".join(chunks) == "Hi stream!"

    # Fallback normalization when usage omitted -> estimated=True
    est_res = normalize_converse_response(
        {"output": {"message": {"content": [{"text": "ok"}]}}, "stopReason": "max_tokens"},
        "claude",
        fallback_in=10,
    )
    assert est_res.finish_reason == "length" and est_res.usage.estimated is True

    # Error mapping
    class _FakeErr(Exception):
        def __init__(self, code: str, status: int) -> None:
            self.response = {"Error": {"Code": code, "Message": "msg"}, "ResponseMetadata": {"HTTPStatusCode": status}}

    e429 = map_bedrock_exception("bedrock", _FakeErr("ThrottlingException", 429))
    assert e429.status_code == 429 and e429.retryable and e429.fallbackable
    e400 = map_bedrock_exception("bedrock", _FakeErr("ValidationException", 400))
    assert e400.status_code == 400 and not e400.fallbackable
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_openai_compat_provider_against_http_mock_server() -> None:
    from sentinel.providers.base import ProviderError
    from sentinel.providers.mock import create_mock_server_app
    from sentinel.providers.openai_compat import OpenAICompatProvider

    mock_app = create_mock_server_app(MockConfig(latency_ms=1.0, ttft_ms=1.0, tokens_per_sec=1000.0))
    transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost:9000") as hc:
        prov = OpenAICompatProvider(
            name="mock-http",
            base_url="http://localhost:9000",
            api_key="test-key",
            allowed_hosts={"localhost"},
            client=hc,
        )
        assert (await prov.health()).healthy is True
        req = ChatCompletionRequest(
            model="mock-fast",
            messages=[ChatMessage(role="user", content="Ping standalone HTTP mock server")],
        )
        res = await prov.complete(req, "mock-fast", timeouts=TimeoutConfig())
        assert "mock-http/mock-fast" in res.content and res.usage.total_tokens > 0

        stream_parts: list[str] = []
        async for ch in prov.stream(req.model_copy(update={"stream": True}), "mock-fast", timeouts=TimeoutConfig()):
            if ch.content:
                stream_parts.append(ch.content)
        assert "mock-http/mock-fast" in "".join(stream_parts)

        emb = await prov.embeddings({"model": "mock-embed", "input": "hello"})
        assert len(emb["data"][0]["embedding"]) == 64

        # Outage injection returns normalized retryable 503 ProviderError
        await hc.post("/_mock/config", json={"outage": True})
        with pytest.raises(ProviderError) as exc_info:
            await prov.complete(req, "mock-fast", timeouts=TimeoutConfig())
        assert exc_info.value.status_code == 503 and exc_info.value.fallbackable

