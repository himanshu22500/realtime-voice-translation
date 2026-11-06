from __future__ import annotations

import asyncio
import io
import json
import logging
import subprocess
import sys

import pytest
from helpers import make_settings
from opentelemetry.sdk.trace.export import ConsoleSpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from rvt import results, telemetry
from rvt.logs import JsonFormatter, setup_logging
from rvt.telemetry import Metrics, make_tracer, watch_loop_lag

# --- telemetry ---------------------------------------------------------------------- #


def test_metrics_render_names():
    m = Metrics()
    m.turns.labels("completed").inc()
    m.stage_seconds.labels("stt", "compute").observe(0.1)
    text = m.render().decode()
    for name in (
        "rvt_sessions_active",
        "rvt_turns_total",
        "rvt_stage_seconds",
        "rvt_eos_to_first_audio_seconds",
        "rvt_endpoint_delay_seconds",
        "rvt_turn_total_seconds",
        "rvt_mt_batch_size",
        "rvt_glossary_terms_total",
        "rvt_event_loop_lag_seconds",
    ):
        assert name in text
    assert 'rvt_turns_total{outcome="completed"} 1.0' in text


def test_each_metrics_has_its_own_registry():
    a, b = Metrics(), Metrics()
    a.turns.labels("completed").inc()
    assert 'outcome="completed"' not in b.render().decode()


def test_make_tracer_with_in_memory_exporter():
    exporter = InMemorySpanExporter()
    tracer = make_tracer(exporter)
    with tracer.start_as_current_span("outer"):
        with tracer.start_as_current_span("inner"):
            pass
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"outer", "inner"}
    assert spans["inner"].parent.span_id == spans["outer"].context.span_id
    resource = spans["outer"].resource.attributes
    assert resource["service.name"] == "realtime-voice-translation"


@pytest.mark.parametrize("kind", ["none", "console"])
def test_make_tracer_kinds(kind, monkeypatch):
    # The console exporter writes from a background thread; keep it off stdout.
    monkeypatch.setattr(
        telemetry, "ConsoleSpanExporter", lambda: ConsoleSpanExporter(out=io.StringIO())
    )
    tracer = make_tracer(kind)
    with tracer.start_as_current_span("x") as span:
        assert span is not None


async def test_watch_loop_lag_records():
    m = Metrics()
    task = asyncio.create_task(watch_loop_lag(m, interval=0.005))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert m.registry.get_sample_value("rvt_event_loop_lag_seconds_count") >= 1


# --- results ------------------------------------------------------------------------ #


def test_run_metadata(monkeypatch):
    monkeypatch.setattr(results, "git_commit", lambda: "abc123")
    settings = make_settings(api_keys="secret-key")
    meta = results.run_metadata(settings, run="unit")
    assert meta["git_commit"] == "abc123"
    assert meta["run"] == "unit"
    hw = meta["hardware"]
    assert {"machine", "system", "cpu_count", "cpu", "memory_gb"} <= set(hw)
    assert meta["versions"]["python"] == sys.version.split()[0]
    assert "numpy" in meta["versions"]
    assert "api_keys" not in meta["settings"]
    assert "secret-key" not in json.dumps(meta)
    assert meta["settings"]["target_lang"] == "es"
    assert "settings" not in results.run_metadata()


def test_hardware_on_linux(monkeypatch):
    monkeypatch.setattr(results.platform, "system", lambda: "Linux")
    hw = results.hardware()
    assert "cpu" in hw and "memory_gb" in hw


def test_sysctl_failure(monkeypatch):
    def boom(*a, **k):
        raise OSError("no sysctl")

    monkeypatch.setattr(results.subprocess, "run", boom)
    assert results._sysctl("hw.memsize") == ""
    assert results.git_commit() == ""


def test_git_commit(monkeypatch):
    def fake_run(args, **kw):
        out = "abc1234\n" if "rev-parse" in args else " M src/x.py\n"
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    monkeypatch.setattr(results.subprocess, "run", fake_run)
    assert results.git_commit() == "abc1234-dirty"


def test_write_and_load_results(tmp_path):
    p1 = results.write_result("latency", {"p50": 1.5}, name="a", directory=tmp_path)
    p2 = results.write_result("accuracy", {"bleu": 30.0}, directory=tmp_path / "x")
    assert p1.name == "latency-a.json"
    assert p2.parent == tmp_path / "x" and p2.name.startswith("accuracy-")
    (tmp_path / "broken.json").write_text("{nope")
    loaded = results.load_results(tmp_path)
    assert loaded == [{"kind": "latency", "p50": 1.5, "_file": str(p1)}]


def test_results_default_directory(tmp_path):
    # conftest chdirs into tmp_path, so the default is tmp_path/benchmarks/results.
    path = results.write_result("x", {"v": "ü"}, name="n")
    assert path.resolve() == (tmp_path / "benchmarks/results/x-n.json").resolve()
    assert "ü" in path.read_text()
    assert results.load_results()[0]["v"] == "ü"


# --- logs --------------------------------------------------------------------------- #


def test_json_formatter_includes_extra_fields():
    logger = logging.getLogger("rvt.test")
    record = logger.makeRecord(
        "rvt.test",
        logging.INFO,
        __file__,
        1,
        "turn %s done",
        (3,),
        None,
        extra={"session_id": "s1", "timings_ms": {"stt": 12.5}},
    )
    out = json.loads(JsonFormatter().format(record))
    assert out["msg"] == "turn 3 done"
    assert out["level"] == "INFO" and out["logger"] == "rvt.test"
    assert out["session_id"] == "s1" and out["timings_ms"] == {"stt": 12.5}
    assert out["ts"].endswith("Z")
    assert "args" not in out and "lineno" not in out


def test_json_formatter_exception():
    try:
        raise ValueError("bad")
    except ValueError:
        record = logging.getLogger("x").makeRecord(
            "x", logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
        )
    out = json.loads(JsonFormatter().format(record))
    assert "ValueError: bad" in out["exc"]


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.mark.parametrize("fmt", ["json", "text"])
def test_setup_logging(restore_logging, fmt):
    setup_logging("WARNING", fmt)
    root = logging.getLogger()
    assert root.level == logging.WARNING
    assert len(root.handlers) == 1
    is_json = isinstance(root.handlers[0].formatter, JsonFormatter)
    assert is_json == (fmt == "json")
    assert logging.getLogger("uvicorn.access").propagate
    assert logging.getLogger("httpx").level == logging.WARNING
