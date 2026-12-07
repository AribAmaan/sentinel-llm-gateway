"""Fire-and-forget async Kafka producer with local JSONL spool & graceful drain."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Any

from sentinel.events.buffer import BoundedEventBuffer
from sentinel.events.schema import TOPIC_V1, RequestEventV1
from sentinel.obs.metrics import SentinelMetrics

logger = logging.getLogger(__name__)


class EventProducer:
    """Emits `sentinel.requests.v1` events asynchronously — never blocks the request path."""

    def __init__(
        self,
        *,
        metrics: SentinelMetrics,
        kafka_enabled: bool = False,
        bootstrap_servers: str = "localhost:9092",
        topic: str = TOPIC_V1,
        linger_ms: int = 20,
        compression: str = "gzip",
        spool_path: str | Path | None = None,
        spool_enabled: bool = True,
        buffer_size: int = 10_000,
    ) -> None:
        self.metrics = metrics
        self.kafka_enabled = kafka_enabled
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.linger_ms = linger_ms
        self.compression = compression
        self.spool_enabled = spool_enabled
        self.spool_path = Path(spool_path) if spool_path else None
        self.buffer = BoundedEventBuffer(max_size=buffer_size)

        self._kafka: Any | None = None
        self._task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._flush_lock = asyncio.Lock()
        self._stopping = False
        self.flushed_total: int = 0
        self.recent_events: list[dict[str, Any]] = []  # Rolling 200-event ring for live UI

    async def start(self) -> None:
        if self.spool_enabled and self.spool_path is not None:
            self.spool_path.parent.mkdir(parents=True, exist_ok=True)
        if self.kafka_enabled:
            try:
                from aiokafka import AIOKafkaProducer  # type: ignore[import-not-found]

                self._kafka = AIOKafkaProducer(
                    bootstrap_servers=self.bootstrap_servers,
                    linger_ms=self.linger_ms,
                    compression_type=self.compression,
                )
                await self._kafka.start()
            except Exception as exc:
                logger.warning(
                    "Kafka unavailable (%s); continuing with local buffer/spool (never blocks requests)",
                    exc,
                )
                self._kafka = None
        self._stopping = False
        self._task = asyncio.create_task(self._drain_loop(), name="sentinel-event-drain")

    def emit_nowait(self, event: RequestEventV1) -> bool:
        """Enqueue an event in O(1) synchronous time. Drops safely if buffer is full."""
        ok = self.buffer.push_nowait(event)
        if not ok:
            self.metrics.events_dropped_total.inc()
            return False
        self.metrics.events_emitted_total.inc()
        # Keep lightweight in-memory tail for dashboard live feed (already privacy-scrubbed!)
        self.recent_events.append(event.model_dump(mode="json"))
        if len(self.recent_events) > 200:
            del self.recent_events[: len(self.recent_events) - 200]
        self._wake.set()
        return True

    async def flush_now(self) -> int:
        """Drain all currently buffered events immediately (waits for any in-flight batch)."""
        drained = 0
        async with self._flush_lock:
            while len(self.buffer) > 0:
                batch = self.buffer.pop_batch(256)
                if not batch:
                    break
                await self._write_batch(batch)
                drained += len(batch)
        return drained

    async def _write_batch(self, batch: list[RequestEventV1]) -> None:
        lines: list[str] = []
        for ev in batch:
            line = ev.to_json_line()
            lines.append(line)
            if self._kafka is not None:
                try:
                    await self._kafka.send(
                        self.topic,
                        key=ev.partition_key(),
                        value=line.encode("utf-8"),
                    )
                except Exception:
                    self.metrics.events_dropped_total.inc()

        if self.spool_enabled and self.spool_path is not None and lines:
            payload = "\n".join(lines) + "\n"
            try:
                await asyncio.to_thread(self._append_spool, payload)
            except Exception as exc:
                logger.debug("Spool write failed: %s", exc)
        self.flushed_total += len(batch)

    def _append_spool(self, payload: str) -> None:
        assert self.spool_path is not None
        self.spool_path.parent.mkdir(parents=True, exist_ok=True)
        with self.spool_path.open("a", encoding="utf-8") as fh:
            fh.write(payload)

    async def _drain_loop(self) -> None:
        while not self._stopping:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=0.25)
            self._wake.clear()
            async with self._flush_lock:
                batch = self.buffer.pop_batch(256)
                if batch:
                    await self._write_batch(batch)

    async def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        if self._task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._task, timeout=3.0)
            self._task = None
        await self.flush_now()
        if self._kafka is not None:
            with contextlib.suppress(Exception):
                await self._kafka.stop()
            self._kafka = None
