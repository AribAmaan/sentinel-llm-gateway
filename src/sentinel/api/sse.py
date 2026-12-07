"""SSE formatting helpers, heartbeat comments, and chunked cached-response replay."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from sentinel.schemas import UsageInfo


def format_sse_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    role: str | None = None,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
    usage: UsageInfo | None = None,
) -> bytes:
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls

    frame: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        frame["usage"] = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }
    return f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode()


def format_sse_error(message: str, *, code: str = "guardrail_blocked", flags: list[str] | None = None) -> bytes:
    payload: dict[str, Any] = {
        "error": {
            "message": message,
            "type": code,
            "code": code,
        }
    }
    if flags:
        payload["error"]["flags"] = flags
    return f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


SSE_DONE = b"data: [DONE]\n\n"
SSE_HEARTBEAT = b": sentinel-heartbeat\n\n"


async def replay_cached_sse(
    *,
    completion_id: str,
    model: str,
    content: str,
    usage: UsageInfo,
    chunk_size: int = 24,
    chunk_delay_s: float = 0.001,
    include_usage: bool = True,
) -> AsyncIterator[bytes]:
    """Replay a cached response via realistic SSE chunking so streaming clients behave identically."""
    created = int(time.time())
    yield format_sse_chunk(
        completion_id=completion_id,
        created=created,
        model=model,
        role="assistant",
        content="",
    )
    if content:
        for i in range(0, len(content), max(1, chunk_size)):
            if chunk_delay_s > 0:
                await asyncio.sleep(chunk_delay_s)
            yield format_sse_chunk(
                completion_id=completion_id,
                created=created,
                model=model,
                content=content[i : i + chunk_size],
            )
    yield format_sse_chunk(
        completion_id=completion_id,
        created=created,
        model=model,
        finish_reason="stop",
        usage=usage if include_usage else None,
    )
    yield SSE_DONE
