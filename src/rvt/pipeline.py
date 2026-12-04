"""One turn through the cascade: STT → MT (with the glossary) → TTS → socket.

Model calls block, so each stage has its own thread pool (``StageRunner``)
and every call records how long it **queued** for a worker separately from
how long it **computed**. Under load that split is the profiler: the stage
whose queue grows is the bottleneck.

Translation is batched across sessions (``MTBatcher``): while one batch is on
the GPU, requests from every other session pile up and go together in the
next one. NLLB on MPS translates 8 sentences in about the time of 1.5.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace
from opentelemetry.util.types import AttributeValue

from . import glossary as gl
from .audio import pcm16_to_float
from .config import Settings
from .endpointing import TurnEnd
from .engines.base import AudioChunk, Engines, MTRequest
from .languages import get_language
from .llm import LLMError, LLMProvider
from .session import SessionState
from .telemetry import Metrics
from .text import split_sentences


@dataclass(frozen=True)
class StageTiming:
    queue: float
    compute: float


class StageRunner:
    def __init__(self, name: str, workers: int) -> None:
        self.name = name
        self.workers = max(1, workers)
        self.executor = ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix=f"rvt-{name}"
        )

    async def run(self, fn: Callable[..., Any], *args: Any) -> tuple[Any, StageTiming]:
        submitted = time.perf_counter()
        started: list[float] = []

        def call() -> Any:
            started.append(time.perf_counter())
            return fn(*args)

        result = await asyncio.get_running_loop().run_in_executor(self.executor, call)
        done = time.perf_counter()
        return result, StageTiming(started[0] - submitted, done - started[0])

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


@dataclass
class _Pending:
    requests: list[MTRequest]
    future: asyncio.Future
    submitted: float


class MTBatcher:
    """Continuous batching for translation: one batch runs at a time; whatever
    arrived meanwhile (from any session) forms the next batch."""

    def __init__(
        self,
        translate: Callable[[list[MTRequest]], list[str]],
        runner: StageRunner,
        *,
        max_batch: int = 16,
        window_s: float = 0.002,
        metrics: Metrics | None = None,
    ) -> None:
        self.translate_fn = translate
        self.runner = runner
        self.max_batch = max_batch
        self.window_s = window_s
        self.metrics = metrics
        self._queue: asyncio.Queue[_Pending] | None = None
        self._task: asyncio.Task | None = None

    async def translate(
        self, requests: list[MTRequest]
    ) -> tuple[list[str], StageTiming, int]:
        if self._task is None or self._task.done():
            self._queue = asyncio.Queue()
            self._task = asyncio.create_task(self._loop(), name="mt-batcher")
        assert self._queue is not None
        future = asyncio.get_running_loop().create_future()
        await self._queue.put(_Pending(requests, future, time.perf_counter()))
        return await future

    async def _loop(self) -> None:
        queue = self._queue
        assert queue is not None
        while True:
            batch = [await queue.get()]
            size = len(batch[0].requests)
            deadline = time.perf_counter() + self.window_s
            while size < self.max_batch:
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), remaining)
                    except TimeoutError:
                        break
                batch.append(item)
                size += len(item.requests)
            everything = [r for item in batch for r in item.requests]
            started = time.perf_counter()
            if self.metrics:
                self.metrics.mt_batch_size.observe(len(everything))
            try:
                results, timing = await self.runner.run(self.translate_fn, everything)
            except Exception as exc:  # every waiter gets the error
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
                continue
            offset = 0
            for item in batch:
                n = len(item.requests)
                waited = started - item.submitted + timing.queue
                if not item.future.done():
                    item.future.set_result(
                        (
                            results[offset : offset + n],
                            StageTiming(waited, timing.compute),
                            len(everything),
                        )
                    )
                offset += n

    async def close(self) -> None:
        if self._task:
            self._task.cancel()


@dataclass
class GlossaryReport:
    applied: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    repaired: list[str] = field(default_factory=list)


Sender = Callable[[Any], Awaitable[None]]


@dataclass
class TurnOutcome:
    turn: int
    status: str  # completed | dropped | failed
    source_text: str = ""
    target_text: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)


_REPAIR_SYSTEM = (
    "You fix machine translations so they follow a glossary. Change only what "
    "the glossary requires and keep the rest of the draft as it is."
)
_REPAIR_SCHEMA = {
    "type": "object",
    "properties": {"translation": {"type": "string"}},
    "required": ["translation"],
}


def _ns(perf_t: float) -> int:
    """A perf_counter() time as epoch nanoseconds, for span start/end times."""
    return time.time_ns() - int((time.perf_counter() - perf_t) * 1e9)


class Pipeline:
    def __init__(
        self,
        engines: Engines,
        settings: Settings,
        metrics: Metrics,
        tracer: trace.Tracer,
        llm: LLMProvider | None = None,
    ) -> None:
        self.engines = engines
        self.settings = settings
        self.metrics = metrics
        self.tracer = tracer
        self.llm = llm
        stt_workers = settings.stt_workers
        if settings.stt_spillover != "none":
            stt_workers = max(stt_workers, 2)  # primary + overflow in parallel
        self.stt_runner = StageRunner("stt", stt_workers)
        self.vad_runner = (
            StageRunner("vad", settings.vad_workers) if settings.vad_workers else None
        )
        self.mt_runner = StageRunner("mt", settings.mt_workers)
        self.tts_runner = StageRunner("tts", settings.tts_workers)
        self.mt = MTBatcher(
            engines.mt.translate,
            self.mt_runner,
            max_batch=settings.mt_max_batch,
            metrics=metrics,
        )

    async def close(self) -> None:
        await self.mt.close()
        for runner in (self.stt_runner, self.mt_runner, self.tts_runner):
            runner.shutdown()
        if self.vad_runner:
            self.vad_runner.shutdown()

    def _observe(self, stage: str, timing: StageTiming) -> None:
        self.metrics.stage_seconds.labels(stage, "queue").observe(timing.queue)
        self.metrics.stage_seconds.labels(stage, "compute").observe(timing.compute)

    # --- translation with the glossary ------------------------------------------ #

    async def translate(
        self, sentences: list[str], src: str, tgt: str, glossary: dict[str, str]
    ) -> tuple[list[str], GlossaryReport, StageTiming, int]:
        report = GlossaryReport()
        if src == tgt:
            return list(sentences), report, StageTiming(0.0, 0.0), 0
        native = getattr(self.engines.mt, "native_glossary", False)
        if native or not glossary:
            requests = [
                MTRequest(s, src, tgt, glossary if native else {}) for s in sentences
            ]
            out, timing, batch = await self.mt.translate(requests)
        else:
            protected = [gl.protect(s, glossary) for s in sentences]
            requests = [MTRequest(p.text, src, tgt) for p in protected]
            raw, timing, batch = await self.mt.translate(requests)
            out = [gl.restore(o, p) for o, p in zip(raw, protected, strict=True)]
            # A lost placeholder: translate again with the term inline.
            retry = [
                i
                for i, (o, p) in enumerate(zip(out, protected, strict=True))
                if p.terms
                and (
                    gl.has_placeholders(o)
                    or not all(gl.contains(o, t) for _, t in p.terms.values())
                )
            ]
            if retry:
                again = [
                    MTRequest(gl.inline(sentences[i], glossary), src, tgt)
                    for i in retry
                ]
                second, timing2, _ = await self.mt.translate(again)
                timing = StageTiming(
                    timing.queue + timing2.queue, timing.compute + timing2.compute
                )
                for i, text in zip(retry, second, strict=True):
                    out[i] = text
        out = [o.strip() for o in out]
        missing: list[tuple[int, str, str]] = []
        for i, sentence in enumerate(sentences):
            for source_term, target_term in gl.matching_terms(
                sentence, glossary
            ).items():
                if gl.contains(out[i], target_term):
                    report.applied.append(source_term)
                else:
                    missing.append((i, source_term, target_term))
        if missing and self.settings.glossary_llm_repair and self.llm is not None:
            await self._repair(out, sentences, missing, src, tgt, glossary, report)
        report.missed = [term for _, term, _ in missing]
        return out, report, timing, batch

    async def _repair(self, out, sentences, missing, src, tgt, glossary, report):
        assert self.llm is not None  # the caller checks
        src_name, tgt_name = get_language(src).name, get_language(tgt).name
        for i in sorted({i for i, _, _ in missing}):
            terms = gl.matching_terms(sentences[i], glossary)
            prompt = (
                f"Source ({src_name}): {sentences[i]}\n"
                f"Draft translation ({tgt_name}): {out[i]}\n"
                "Glossary (source term → required translation):\n"
                + "\n".join(f'- "{s}" → "{t}"' for s, t in terms.items())
            )
            try:
                result = await self.llm.complete(
                    prompt, system=_REPAIR_SYSTEM, json_schema=_REPAIR_SCHEMA
                )
                fixed = str((result.structured or {}).get("translation", "")).strip()
            except LLMError:
                continue
            if fixed:
                out[i] = fixed
        still = []
        for i, source_term, target_term in missing:
            if gl.contains(out[i], target_term):
                report.applied.append(source_term)
                report.repaired.append(source_term)
            else:
                still.append((i, source_term, target_term))
        missing[:] = still

    # --- one turn --------------------------------------------------------------- #

    async def run_turn(
        self,
        turn: TurnEnd,
        state: SessionState,
        send_json: Sender,
        send_bytes: Sender,
    ) -> TurnOutcome:
        src, tgt = state.source_lang, state.target_lang
        glossary = state.glossary()
        eos = turn.speech_end_at
        timings: dict[str, float] = {
            "speech_ms": turn.speech_ms,
            "endpoint_delay": (turn.endpoint_at - eos) * 1000,
        }
        self.metrics.endpoint_delay.observe(turn.endpoint_at - eos)
        outcome = TurnOutcome(turn=turn.turn, status="failed", timings_ms=timings)
        attrs: dict[str, AttributeValue] = {
            "rvt.session_id": state.id,
            "rvt.turn": turn.turn,
            "rvt.source_lang": src,
            "rvt.target_lang": tgt,
            "rvt.speech_ms": turn.speech_ms,
        }
        with self.tracer.start_as_current_span(
            "turn", attributes=attrs, start_time=_ns(eos)
        ) as span:
            endpoint = self.tracer.start_span("vad.endpoint", start_time=_ns(eos))
            endpoint.set_attribute("rvt.forced", turn.forced)
            endpoint.end(end_time=_ns(turn.endpoint_at))

            # --- STT ---
            with self.tracer.start_as_current_span("stt") as stt_span:
                whisper = get_language(src).whisper
                transcript, t = await self.stt_runner.run(
                    self.engines.stt.transcribe, pcm16_to_float(turn.pcm), whisper
                )
                stt_span.set_attribute("rvt.queue_ms", t.queue * 1000)
                stt_span.set_attribute("rvt.chars", len(transcript.text))
                stt_engine = transcript.engine or self.engines.stt.name
                stt_span.set_attribute("rvt.engine", stt_engine)
            self._observe("stt", t)
            self.metrics.stt_turns.labels(stt_engine).inc()
            timings["stt_queue"], timings["stt"] = t.queue * 1000, t.compute * 1000
            text = transcript.text.strip()
            if not text:
                await send_json(
                    {
                        "type": "turn_dropped",
                        "turn": turn.turn,
                        "reason": "no speech recognised",
                    }
                )
                self.metrics.turns.labels("dropped").inc()
                span.set_attribute("rvt.outcome", "dropped")
                outcome.status = "dropped"
                return outcome
            await send_json(
                {"type": "transcript", "turn": turn.turn, "text": text, "language": src}
            )

            # --- MT ---
            sentences = split_sentences(text) or [text]
            with self.tracer.start_as_current_span("mt") as mt_span:
                translated, report, t, batch = await self.translate(
                    sentences, src, tgt, glossary
                )
                mt_span.set_attribute("rvt.queue_ms", t.queue * 1000)
                mt_span.set_attribute("rvt.batch_size", batch)
                mt_span.set_attribute("rvt.sentences", len(sentences))
                mt_span.set_attribute("rvt.glossary_missed", len(report.missed))
            self._observe("mt", t)
            timings["mt_queue"], timings["mt"] = t.queue * 1000, t.compute * 1000
            for name, terms in (("applied", report.applied), ("missed", report.missed)):
                if terms:
                    self.metrics.glossary_terms.labels(name).inc(len(terms))
            target_text = " ".join(translated)
            await send_json(
                {
                    "type": "translation",
                    "turn": turn.turn,
                    "text": target_text,
                    "source_lang": src,
                    "target_lang": tgt,
                    "glossary": {
                        "applied": report.applied,
                        "missed": report.missed,
                        "repaired": report.repaired,
                    },
                }
            )

            # --- TTS, sentence by sentence; the first one goes out first ---
            first_sent: float | None = None
            with self.tracer.start_as_current_span("tts") as tts_span:
                for index, sentence in enumerate(translated):
                    if not sentence:
                        continue
                    chunks, t = await self.tts_runner.run(
                        _synthesize, self.engines.tts, sentence, tgt
                    )
                    self._observe("tts", t)
                    if index == 0:
                        timings["tts_queue"] = t.queue * 1000
                        timings["tts_first"] = t.compute * 1000
                    for chunk in chunks:
                        if first_sent is None:
                            await send_json(
                                {
                                    "type": "audio_start",
                                    "turn": turn.turn,
                                    "sample_rate": chunk.sample_rate,
                                    "encoding": "pcm_s16le",
                                }
                            )
                        await send_bytes(chunk.pcm)
                        if first_sent is None:
                            first_sent = time.perf_counter()
                            tts_span.add_event("first_audio_byte")
            await send_json({"type": "audio_end", "turn": turn.turn})
            done = time.perf_counter()
            if first_sent is not None:
                timings["eos_to_first_audio"] = (first_sent - eos) * 1000
                self.metrics.eos_to_first_audio.observe(first_sent - eos)
                span.set_attribute(
                    "rvt.eos_to_first_audio_ms", (first_sent - eos) * 1000
                )
            timings["total"] = (done - eos) * 1000
            self.metrics.turn_total.observe(done - eos)
            self.metrics.turns.labels("completed").inc()
            span.set_attribute("rvt.outcome", "completed")
            await send_json(
                {
                    "type": "turn_metrics",
                    "turn": turn.turn,
                    "timings_ms": {k: round(v, 1) for k, v in timings.items()},
                }
            )
        outcome.status = "completed"
        outcome.source_text, outcome.target_text = text, target_text
        return outcome


def _synthesize(tts, text: str, language: str) -> list[AudioChunk]:
    return list(tts.synthesize(text, language))
