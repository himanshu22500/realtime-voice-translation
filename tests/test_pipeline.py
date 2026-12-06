from __future__ import annotations

import asyncio
import time

import pytest
from helpers import FakeLLM, make_settings, pcm, tone
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from rvt.endpointing import TurnEnd
from rvt.engines.base import MTRequest
from rvt.engines.stub import StubMT, StubSTT, StubTTS, stub_engines
from rvt.llm import LLMError, LLMResult
from rvt.pipeline import MTBatcher, Pipeline, StageRunner
from rvt.session import SessionState
from rvt.telemetry import Metrics, make_tracer

PO = {"purchase order": "orden de compra"}


class LosesPlaceholders:
    """Drops ``[Tn]`` tokens (like a model that mangles them), else echoes."""

    name = "lossy"
    native_glossary = False

    def __init__(self) -> None:
        self.requests: list[list[MTRequest]] = []

    def translate(self, requests: list[MTRequest]) -> list[str]:
        self.requests.append(list(requests))
        return [
            " ".join(w for w in r.text.split() if not w.startswith("[T"))
            for r in requests
        ]


class Constant:
    name = "constant"
    native_glossary = False

    def __init__(self, text: str) -> None:
        self.text = text
        self.batches: list[int] = []

    def translate(self, requests):
        self.batches.append(len(requests))
        return [self.text for _ in requests]


class Native:
    name = "native"
    native_glossary = True

    def __init__(self) -> None:
        self.requests: list[MTRequest] = []

    def translate(self, requests):
        self.requests.extend(requests)
        return [f"<{r.text}>" for r in requests]


def make_pipeline(mt=None, stt=None, tts=None, llm=None, exporter=None, **settings):
    engines = stub_engines(stt=stt, mt=mt, tts=tts)
    tracer = make_tracer(exporter or InMemorySpanExporter())
    return Pipeline(engines, make_settings(**settings), Metrics(), tracer, llm)


@pytest.fixture
async def closing():
    made: list[Pipeline] = []
    yield made
    for p in made:
        await p.close()


# --- StageRunner / MTBatcher -------------------------------------------------------- #


async def test_stage_runner_splits_queue_and_compute():
    runner = StageRunner("t", 1)
    try:
        slow = asyncio.create_task(runner.run(time.sleep, 0.1))
        await asyncio.sleep(0.01)
        _, timing = await runner.run(lambda: None)
        await slow
        assert timing.queue >= 0.05  # waited for the busy worker
        assert timing.compute >= 0
    finally:
        runner.shutdown()


async def test_mt_batcher_batches_concurrent_callers():
    mt = StubMT(delay_s=0.01)
    runner = StageRunner("mt", 1)
    metrics = Metrics()
    batcher = MTBatcher(mt.translate, runner, max_batch=16, metrics=metrics)
    try:
        calls = [
            [MTRequest(f"word{i} a", "en", "es"), MTRequest(f"word{i} b", "en", "es")]
            for i in range(5)
        ]
        results = await asyncio.gather(*(batcher.translate(c) for c in calls))
        assert mt.batches == [10]  # one engine call for all five callers
        for i, (texts, timing, batch) in enumerate(results):
            assert texts == [f"(es) word{i} a", f"(es) word{i} b"]
            assert batch == 10
            assert timing.compute >= 0.01
        assert metrics.registry.get_sample_value("rvt_mt_batch_size_sum") == 10
    finally:
        await batcher.close()
        runner.shutdown()


async def test_mt_batcher_respects_max_batch():
    mt = StubMT()
    runner = StageRunner("mt", 1)
    batcher = MTBatcher(mt.translate, runner, max_batch=2)
    try:
        results = await asyncio.gather(
            *(batcher.translate([MTRequest(f"w{i}", "en", "de")]) for i in range(5))
        )
        assert [r[0] for r in results] == [[f"(de) w{i}"] for i in range(5)]
        assert sum(mt.batches) == 5 and max(mt.batches) <= 2
    finally:
        await batcher.close()
        runner.shutdown()


async def test_mt_batcher_error_reaches_every_waiter_and_recovers():
    state = {"fail": True}

    def translate(requests):
        if state["fail"]:
            raise RuntimeError("gpu fell over")
        return [r.text for r in requests]

    runner = StageRunner("mt", 1)
    batcher = MTBatcher(translate, runner)
    try:
        got = await asyncio.gather(
            *(batcher.translate([MTRequest("x", "en", "es")]) for _ in range(3)),
            return_exceptions=True,
        )
        assert all(isinstance(g, RuntimeError) for g in got)
        state["fail"] = False
        texts, _, _ = await batcher.translate([MTRequest("y", "en", "es")])
        assert texts == ["y"]
    finally:
        await batcher.close()
        runner.shutdown()


# --- translate with the glossary ---------------------------------------------------- #


async def test_translate_placeholders_applied(closing):
    mt = StubMT({"send": "envía", "the": "la", "today": "hoy"})
    p = make_pipeline(mt=mt)
    closing.append(p)
    out, report, _, batch = await p.translate(
        ["Send the purchase order today."], "en", "es", PO
    )
    assert out == ["envía la orden de compra hoy."]
    assert report.applied == ["purchase order"] and report.missed == []
    assert mt.batches == [1] and batch == 1  # no retry needed


async def test_translate_lost_placeholder_triggers_inline_retry(closing):
    mt = LosesPlaceholders()
    p = make_pipeline(mt=mt)
    closing.append(p)
    out, report, _, _ = await p.translate(
        ["Send the purchase order today.", "Nothing to protect here."],
        "en",
        "es",
        PO,
    )
    assert len(mt.requests) == 2
    assert [r.text for r in mt.requests[0]] == [
        "Send the [T0] today.",
        "Nothing to protect here.",
    ]
    # Only the sentence that lost its term is retried, with the term inline.
    assert [r.text for r in mt.requests[1]] == ["Send the orden de compra today."]
    assert out[0] == "Send the orden de compra today."
    assert report.applied == ["purchase order"] and report.missed == []


async def test_translate_reports_misses(closing):
    p = make_pipeline(mt=Constant("algo distinto"))
    closing.append(p)
    out, report, _, _ = await p.translate(["The purchase order."], "en", "es", PO)
    assert out == ["algo distinto"]
    assert report.applied == [] and report.missed == ["purchase order"]
    assert report.repaired == []


async def test_translate_llm_repair_fixes_a_miss(closing):
    llm = FakeLLM(LLMResult(text="", structured={"translation": "La orden de compra."}))
    p = make_pipeline(mt=Constant("El pedido."), llm=llm, glossary_llm_repair=True)
    closing.append(p)
    out, report, _, _ = await p.translate(["The purchase order."], "en", "es", PO)
    assert out == ["La orden de compra."]
    assert report.repaired == ["purchase order"]
    assert report.applied == ["purchase order"] and report.missed == []
    prompt = llm.calls[0]["prompt"]
    assert "Source (English): The purchase order." in prompt
    assert "Draft translation (Spanish): El pedido." in prompt
    assert '"purchase order" → "orden de compra"' in prompt


async def test_translate_llm_repair_failure_keeps_the_miss(closing):
    llm = FakeLLM(LLMError("down"))
    p = make_pipeline(mt=Constant("El pedido."), llm=llm, glossary_llm_repair=True)
    closing.append(p)
    out, report, _, _ = await p.translate(["The purchase order."], "en", "es", PO)
    assert out == ["El pedido."]
    assert report.missed == ["purchase order"] and report.repaired == []


async def test_translate_llm_repair_off_by_default(closing):
    llm = FakeLLM(LLMResult(text="", structured={"translation": "orden de compra"}))
    p = make_pipeline(mt=Constant("El pedido."), llm=llm)
    closing.append(p)
    _, report, _, _ = await p.translate(["The purchase order."], "en", "es", PO)
    assert report.missed == ["purchase order"] and llm.calls == []


async def test_translate_same_language_is_a_passthrough(closing):
    mt = StubMT()
    p = make_pipeline(mt=mt)
    closing.append(p)
    out, report, timing, batch = await p.translate(["Hi there."], "en", "en", PO)
    assert out == ["Hi there."] and batch == 0 and mt.batches == []


async def test_translate_native_glossary_engine_gets_the_glossary(closing):
    mt = Native()
    p = make_pipeline(mt=mt)
    closing.append(p)
    out, _, _, _ = await p.translate(["The purchase order."], "en", "es", PO)
    assert mt.requests[0].glossary == PO
    assert mt.requests[0].text == "The purchase order."  # no placeholders


# --- one turn ----------------------------------------------------------------------- #


def turn_end(turn: int = 1, speech_s: float = 0.5) -> TurnEnd:
    now = time.perf_counter()
    return TurnEnd(
        turn=turn,
        pcm=pcm(tone(speech_s)),
        speech_ms=speech_s * 1000,
        speech_end_at=now - 0.2,
        endpoint_at=now,
    )


class Recorder:
    def __init__(self) -> None:
        self.items: list = []

    async def send_json(self, payload):
        self.items.append(payload)

    async def send_bytes(self, data):
        self.items.append(data)

    def kinds(self) -> list[str]:
        out = []
        for item in self.items:
            kind = "bytes" if isinstance(item, bytes) else item["type"]
            if not (kind == "bytes" and out and out[-1] == "bytes"):
                out.append(kind)
        return out

    def event(self, kind: str) -> dict:
        return next(i for i in self.items if isinstance(i, dict) and i["type"] == kind)


async def test_run_turn_event_order_and_spans(closing):
    exporter = InMemorySpanExporter()
    stt = StubSTT(script=["Send the purchase order today. It is very urgent."])
    p = make_pipeline(stt=stt, tts=StubTTS(sample_rate=22050), exporter=exporter)
    closing.append(p)
    state = SessionState(id="sess1", source_lang="en", target_lang="es")
    state.glossaries["en-es"] = PO
    rec = Recorder()
    outcome = await p.run_turn(turn_end(), state, rec.send_json, rec.send_bytes)

    assert rec.kinds() == [
        "transcript",
        "translation",
        "audio_start",
        "bytes",
        "audio_end",
        "turn_metrics",
    ]
    assert rec.event("transcript") == {
        "type": "transcript",
        "turn": 1,
        "text": "Send the purchase order today. It is very urgent.",
        "language": "en",
    }
    translation = rec.event("translation")
    assert "orden de compra" in translation["text"]
    assert translation["glossary"]["applied"] == ["purchase order"]
    assert rec.event("audio_start")["sample_rate"] == 22050
    timings = rec.event("turn_metrics")["timings_ms"]
    for key in (
        "speech_ms",
        "endpoint_delay",
        "stt_queue",
        "stt",
        "mt_queue",
        "mt",
        "tts_queue",
        "tts_first",
        "eos_to_first_audio",
        "total",
    ):
        assert key in timings
    assert timings["endpoint_delay"] == pytest.approx(200, abs=5)
    assert timings["eos_to_first_audio"] >= timings["endpoint_delay"]
    assert outcome.status == "completed"
    assert outcome.source_text.startswith("Send the")
    assert outcome.target_text == translation["text"]

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"turn", "vad.endpoint", "stt", "mt", "tts"} <= set(spans)
    root = spans["turn"]
    for name in ("vad.endpoint", "stt", "mt", "tts"):
        assert spans[name].parent.span_id == root.context.span_id
    assert root.attributes["rvt.session_id"] == "sess1"
    assert root.attributes["rvt.outcome"] == "completed"
    assert spans["mt"].attributes["rvt.sentences"] == 2
    assert [e.name for e in spans["tts"].events] == ["first_audio_byte"]
    assert spans["stt"].attributes["rvt.engine"] == "stub"
    assert (
        p.metrics.registry.get_sample_value("rvt_turns_total", {"outcome": "completed"})
        == 1
    )
    assert (
        p.metrics.registry.get_sample_value("rvt_stt_turns_total", {"engine": "stub"})
        == 1
    )
    assert (
        p.metrics.registry.get_sample_value(
            "rvt_glossary_terms_total", {"result": "applied"}
        )
        == 1
    )


async def test_run_turn_empty_transcript_is_dropped(closing):
    exporter = InMemorySpanExporter()
    p = make_pipeline(stt=StubSTT(script=["  "]), exporter=exporter)
    closing.append(p)
    rec = Recorder()
    outcome = await p.run_turn(
        turn_end(turn=4), SessionState(), rec.send_json, rec.send_bytes
    )
    assert outcome.status == "dropped"
    assert rec.items == [
        {"type": "turn_dropped", "turn": 4, "reason": "no speech recognised"}
    ]
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["turn"].attributes["rvt.outcome"] == "dropped"
    assert "mt" not in spans


async def test_run_turn_without_audio_has_no_first_audio_timing(closing):
    class Silent:
        name = "silent"

        def synthesize(self, text, language):
            return iter(())

    p = make_pipeline(tts=Silent())
    closing.append(p)
    rec = Recorder()
    await p.run_turn(turn_end(), SessionState(), rec.send_json, rec.send_bytes)
    assert rec.kinds() == ["transcript", "translation", "audio_end", "turn_metrics"]
    assert "eos_to_first_audio" not in rec.event("turn_metrics")["timings_ms"]


def test_spillover_gives_the_stt_stage_two_workers(closing):
    p = make_pipeline(stt_spillover="faster-whisper")
    closing.append(p)
    assert p.stt_runner.workers == 2
    q = make_pipeline(stt_spillover="faster-whisper", stt_workers=3)
    closing.append(q)
    assert q.stt_runner.workers == 3
