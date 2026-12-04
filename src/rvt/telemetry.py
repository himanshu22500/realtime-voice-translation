"""Observability: an OpenTelemetry span per pipeline stage, Prometheus metrics.

Each app gets its own Prometheus registry (so tests can build many apps), and
its tracer is passed in rather than taken from the global provider.
"""

from __future__ import annotations

import asyncio
import time

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

LATENCY_BUCKETS = (
    0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0,
)  # fmt: skip


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.sessions_active = Gauge(
            "rvt_sessions_active", "Open WebSocket sessions", registry=r
        )
        self.turns = Counter(
            "rvt_turns_total", "Turns by outcome", ["outcome"], registry=r
        )
        self.stage_seconds = Histogram(
            "rvt_stage_seconds",
            "Time per pipeline stage, split into queue wait and compute",
            ["stage", "phase"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.eos_to_first_audio = Histogram(
            "rvt_eos_to_first_audio_seconds",
            "Last speech frame received to first translated audio byte sent",
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.endpoint_delay = Histogram(
            "rvt_endpoint_delay_seconds",
            "Last speech frame received to turn end decided (VAD hangover)",
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.turn_total = Histogram(
            "rvt_turn_total_seconds",
            "Last speech frame received to last audio byte sent",
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.stt_turns = Counter(
            "rvt_stt_turns_total",
            "Turns decoded, by STT engine (spill-over shows here)",
            ["engine"],
            registry=r,
        )
        self.mt_batch_size = Histogram(
            "rvt_mt_batch_size",
            "Sentences per translation batch (batched across sessions)",
            buckets=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32),
            registry=r,
        )
        self.glossary_terms = Counter(
            "rvt_glossary_terms_total",
            "Glossary terms seen in source text, by result",
            ["result"],
            registry=r,
        )
        self.store_errors = Counter(
            "rvt_store_errors_total",
            "Session store (Redis) operations that failed",
            registry=r,
        )
        self.loop_lag = Histogram(
            "rvt_event_loop_lag_seconds",
            "How late the event loop runs a 50 ms timer (blocking work on it)",
            buckets=(0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=r,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)


def make_tracer(exporter: str | SpanExporter = "none") -> trace.Tracer:
    """A tracer for the app. ``exporter``: none | console | otlp, or an
    exporter instance (tests pass an in-memory one)."""
    provider = TracerProvider(
        resource=Resource.create({"service.name": "realtime-voice-translation"})
    )
    if isinstance(exporter, SpanExporter):
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider.get_tracer("rvt")


async def watch_loop_lag(metrics: Metrics, interval: float = 0.05) -> None:
    """Record event-loop lag forever: if VAD or anything else blocks the loop,
    every session's audio handling stalls, and this shows it."""
    while True:
        start = time.perf_counter()
        await asyncio.sleep(interval)
        metrics.loop_lag.observe(max(0.0, time.perf_counter() - start - interval))
