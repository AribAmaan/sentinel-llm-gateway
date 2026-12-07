"""Per-stage latency span timer + optional native OTLP/JSON exporter (Langfuse / OpenTelemetry)."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Iterator
from typing import Any

import httpx


class StageTimer:
    """Zero-allocation perf_counter recorder for each gateway lifecycle stage."""

    def __init__(self) -> None:
        self.request_start = time.perf_counter()
        self.stages_ms: dict[str, float] = {}
        self.upstream_ms: float = 0.0

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = (time.perf_counter() - t0) * 1000.0
            self.stages_ms[name] = self.stages_ms.get(name, 0.0) + dt
            if name == "upstream":
                self.upstream_ms += dt

    def total_ms(self) -> float:
        return (time.perf_counter() - self.request_start) * 1000.0

    def overhead_ms(self) -> float:
        return max(0.0, self.total_ms() - self.upstream_ms)

    def rounded_stages(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.stages_ms.items()}


class OTLPTracer:
    """Lightweight fire-and-forget OTLP/HTTP JSON span exporter (Langfuse v3/v4 compatible)."""

    def __init__(self, endpoint: str = "", auth_header: str = "") -> None:
        self.endpoint = endpoint.strip()
        self.auth_header = auth_header.strip()
        self._enabled = bool(self.endpoint)
        self._client: httpx.AsyncClient | None = (
            httpx.AsyncClient(timeout=2.0) if self._enabled else None
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    def export_nowait(
        self,
        *,
        request_id: str,
        name: str,
        duration_ms: float,
        attributes: dict[str, Any],
    ) -> None:
        if not self._enabled or self._client is None:
            return
        asyncio.create_task(
            self._send(request_id=request_id, name=name, duration_ms=duration_ms, attributes=attributes)
        )

    async def _send(
        self,
        *,
        request_id: str,
        name: str,
        duration_ms: float,
        attributes: dict[str, Any],
    ) -> None:
        assert self._client is not None
        end_ns = time.time_ns()
        start_ns = max(0, end_ns - int(duration_ms * 1_000_000))
        otlp_attrs = [
            {"key": k, "value": {"stringValue": str(v)}}
            for k, v in attributes.items()
            if v is not None
        ]
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "sentinel-gateway"}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "sentinel.api"},
                            "spans": [
                                {
                                    "traceId": uuid.uuid4().hex,
                                    "spanId": uuid.uuid4().hex[:16],
                                    "name": name,
                                    "startTimeUnixNano": str(start_ns),
                                    "endTimeUnixNano": str(end_ns),
                                    "attributes": otlp_attrs
                                    + [{"key": "sentinel.request_id", "value": {"stringValue": request_id}}],
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        headers = {"Content-Type": "application/json"}
        if self.auth_header:
            headers["Authorization"] = self.auth_header
        with contextlib.suppress(Exception):
            await self._client.post(self.endpoint, json=payload, headers=headers)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
