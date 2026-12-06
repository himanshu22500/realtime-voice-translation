"""Load test, stage-benchmark plumbing, README report and CLI commands."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import uvicorn
from helpers import make_settings, utterance
from typer.testing import CliRunner

from rvt import bench, cli, loadtest, report, results
from rvt.audio import write_wav
from rvt.client import SessionResult, UtteranceResult
from rvt.engines.stub import StubMT, StubSTT, StubTTS, stub_engines
from rvt.server import create_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def stub_server(request):
    port = _free_port()
    app = create_app(
        make_settings(**getattr(request, "param", {})),
        engines=stub_engines(stt=StubSTT(["hello there"])),
        warmup=False,
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/readyz").status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(0.02)
    yield f"ws://127.0.0.1:{port}/v1/stream"
    server.should_exit = True
    thread.join(timeout=10)


METRICS = """\
rvt_mt_batch_size_bucket{le="1.0"} %d
rvt_mt_batch_size_bucket{le="+Inf"} %d
rvt_mt_batch_size_sum %d
rvt_mt_batch_size_count %d
rvt_event_loop_lag_seconds_bucket{le="0.05"} %d
rvt_event_loop_lag_seconds_bucket{le="+Inf"} %d
rvt_event_loop_lag_seconds_sum 0.1
rvt_event_loop_lag_seconds_count %d
rvt_stt_turns_total{engine="mlx-whisper"} %d
rvt_stt_turns_total{engine="faster-whisper"} %d
"""


def _utt(latency: float | None, timings: dict | None = None) -> UtteranceResult:
    u = UtteranceResult(index=0, completed=latency is not None)
    if latency is not None:
        u.speech_end_sent, u.first_audio_at = 10.0, 10.0 + latency
    if timings:
        u.server_timings.append(timings)
    return u


def test_level_summary_percentiles_and_profile():
    timings = {"stt_queue": 5.0, "stt": 100.0, "mt_queue": 1.0, "mt": 50.0}
    utts = [_utt(0.5 + i / 10, timings) for i in range(10)] + [_utt(None)]
    utts[-1].dropped.append("overloaded")
    level = loadtest.LevelResult(
        sessions=2,
        turns_expected=11,
        results=[SessionResult(utterances=utts)],
        wall_s=3.0,
        metrics_before=METRICS % (0, 0, 0, 0, 0, 0, 0, 3, 0),
        metrics_after=METRICS % (2, 4, 10, 4, 18, 20, 20, 10, 4),
    )
    s = level.summary()
    assert s["turns_completed"] == 10 and s["completion_rate"] == round(10 / 11, 4)
    assert s["latency_ms"]["p50"] == pytest.approx(950.0)
    assert s["latency_ms"]["n"] == 10
    assert s["server_stages"]["stt"]["mean_ms"] == 100.0
    assert s["server_stages"]["stt_queue"]["mean_ms"] == 5.0
    assert s["dropped"] == {"overloaded": 1}
    assert s["mt_batch_size_mean"] == 2.5
    assert s["event_loop_lag_p_over_50ms"] == 0.1
    assert s["stt_turns_by_engine"] == {"mlx-whisper": 7, "faster-whisper": 4}


def test_percentile_and_gap_are_deterministic():
    assert loadtest.percentile([], 50) is None
    assert loadtest.percentile([1, 2, 3], 50) == 2
    assert loadtest.rng_gap(0, 3) == loadtest.rng_gap(0, 3)
    assert 0.5 <= loadtest.rng_gap(1, 2) <= 1.5


def test_load_audio(tmp_path):
    with pytest.raises(FileNotFoundError):
        loadtest.load_audio(tmp_path)
    write_wav(tmp_path / "a.wav", np.zeros(8000, dtype=np.float32), 8000)
    clips = loadtest.load_audio(tmp_path)
    assert len(clips) == 1 and len(clips[0]) == 16000


def test_sentences_ship_with_the_package():
    lines = loadtest.sentences()
    assert len(lines) == 20 and all(lines)


@pytest.mark.parametrize(
    "stub_server", [{}, {"vad_workers": 2}], indirect=True, ids=["vad-loop", "vad-pool"]
)
async def test_run_level_against_stub_server(stub_server):
    clips = [utterance(0.5, 0.1, 0.1), utterance(0.4, 0.1, 0.1)]
    level = await loadtest.run_level(
        stub_server,
        clips,
        sessions=2,
        turns=2,
        seed=0,
        ramp_s=0.2,
        source_lang="en",
        target_lang="es",
    )
    s = level.summary()
    assert s["turns_expected"] == 4
    assert s["completion_rate"] == 1.0
    assert s["latency_ms"]["p50"] is not None
    assert s["server_stages"]["eos_to_first_audio"]["mean_ms"] is not None
    assert "rvt_mt_batch_size" in level.metrics_after


def test_loadtest_cli_writes_result(stub_server, tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path / "results")
    audio = tmp_path / "audio"
    write_wav(audio / "0.wav", utterance(0.5, 0.1, 0.1), 16000)
    out = CliRunner().invoke(
        cli.app,
        [
            "loadtest",
            "--url",
            stub_server,
            "--sessions",
            "1",
            "--turns",
            "1",
            "--audio-dir",
            str(audio),
            "--ramp-s",
            "0",
            "--name",
            "t",
        ],
    )
    assert out.exit_code == 0, out.output
    data = json.loads((tmp_path / "results" / "loadtest-t.json").read_text())
    assert data["kind"] == "loadtest" and data["levels"][0]["sessions"] == 1
    assert data["params"]["server"]["ready"] is True
    assert "hardware" in data["meta"] and "system_load_at_end" in data["meta"]


def test_bench_functions_with_stub_engines(monkeypatch):
    settings = make_settings()
    monkeypatch.setattr(
        "rvt.engines.factory.make_stt", lambda s: StubSTT(["hi"]), raising=True
    )
    monkeypatch.setattr("rvt.engines.factory.make_mt", lambda s: StubMT())
    monkeypatch.setattr("rvt.engines.factory.make_tts", lambda s: StubTTS())
    clips = [np.zeros(16000, dtype=np.float32), np.zeros(8000, dtype=np.float32)]
    stt = bench.bench_stt(settings, clips, repeats=2)
    assert stt["one_clip"]["n"] == 2 and stt["all_clips"]["n"] == 2
    mt = bench.bench_mt(settings, repeats=2, batch_sizes=[1, 4])
    assert mt["batch_4"]["n"] == 2 and "ms_per_sentence" in mt["batch_4"]
    tts = bench.bench_tts(settings, repeats=2)
    assert tts["first_chunk"]["n"] == 2


def _write(directory: Path, name: str, body: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp": "2026-12-06T00:00:00Z",
        "git_commit": "abc123",
        "hardware": {"cpu": "Apple M5", "memory_gb": 16.0, "os": "macOS 27"},
        "system_load_at_start": {"loadavg_1m": 3.2, "swap_used_mb": 2048.0},
    }
    (directory / f"{name}.json").write_text(json.dumps({"meta": meta, **body}))


def test_report_renders_every_kind_and_updates_readme(tmp_path):
    d = tmp_path / "results"
    level = {
        "sessions": 4,
        "turns_expected": 20,
        "completion_rate": 1.0,
        "latency_ms": {"p50": 900.0, "p95": 1200.0, "p99": 1300.0},
        "server_stages": {"stt_queue": {"mean_ms": 3.0}, "stt": {"mean_ms": 150.0}},
        "mt_batch_size_mean": 1.5,
    }
    _write(
        d,
        "loadtest-a",
        {
            "kind": "loadtest",
            "name": "a",
            "title": "Default",
            "command": "rvt loadtest",
            "params": {"source_lang": "en", "target_lang": "es", "turns": 5},
            "levels": [level],
        },
    )
    _write(
        d,
        "stages-a",
        {
            "kind": "stages",
            "name": "a",
            "command": "rvt bench stages",
            "stt": {
                "engine": "mlx-whisper",
                "model": "small",
                "one_clip": {"p50_ms": 140.0, "p95_ms": 160.0, "audio_s": 3.8},
                "all_clips": {"p50_ms": 150.0, "p95_ms": 170.0, "n": 20},
            },
            "mt": {"engine": "nllb", "batch_1": {"p50_ms": 150.0, "p95_ms": 160.0}},
            "tts": {
                "engine": "piper",
                "language": "es",
                "first_chunk": {"p50_ms": 50.0},
            },
        },
    )
    _write(
        d,
        "eval-a",
        {
            "kind": "eval",
            "name": "a",
            "command": "rvt eval flores",
            "params": {"scale_up": "rvt eval flores --n 150"},
            "metrics": {
                "en-es": {
                    "clean": {
                        "n": 100,
                        "completion_rate": 1.0,
                        "chrf": 50.1,
                        "bleu": 20.0,
                        "text_only_chrf": 52.0,
                        "wer": 0.04,
                        "judge_mean": 77.2,
                        "text_only_judge_mean": 83.1,
                        "judge_n": 50,
                    },
                    "phone": {
                        "n": 50,
                        "completion_rate": 0.62,
                        "chrf": 22.8,
                        "clean_same_ids": {"n": 50, "completion_rate": 1.0},
                    },
                }
            },
        },
    )
    _write(
        d,
        "glossary-a",
        {
            "kind": "glossary",
            "name": "a",
            "command": "rvt eval glossary",
            "metrics": {
                "en-es": {
                    "sentences": 40,
                    "terms_expected": 46,
                    "no_enforcement": {"present": 28, "adherence": 0.6087},
                    "placeholders": {
                        "present": 45,
                        "adherence": 0.9783,
                        "inline_retries": 4,
                    },
                }
            },
        },
    )
    text = report.render(d)
    assert "| 4 | 20 | 100.0% | 900.0 ms | 1,200.0 ms" in text
    assert "mlx-whisper (small)" in text and "Apple M5" in text
    assert "load avg 3.2" in text and "en-es" in text
    assert "| 50.1 / 52.0 |" in text and "77.2 / 83.1 (n=50)" in text
    assert "clean, same 50 sentences" in text and "rvt eval flores --n 150" in text
    assert "60.9% (28/46) | 97.8% (45/46) | 4 |" in text

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.START}\nSTALE-BLOCK\n{report.END}\noutro\n")
    assert report.update_readme(readme, d) is True
    assert report.update_readme(readme, d) is False
    body = readme.read_text()
    assert (
        body.startswith("intro")
        and body.endswith("outro\n")
        and "STALE-BLOCK" not in body
    )
    readme.write_text("no markers")
    with pytest.raises(ValueError):
        report.update_readme(readme, d)


def test_report_cli_check(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path / "results")
    readme = tmp_path / "README.md"
    readme.write_text(f"{report.START}\nstale\n{report.END}\n")
    runner = CliRunner()
    assert (
        runner.invoke(cli.app, ["report", "--readme", str(readme), "--check"]).exit_code
        == 1
    )
    assert runner.invoke(cli.app, ["report", "--readme", str(readme)]).exit_code == 0
    assert (
        runner.invoke(cli.app, ["report", "--readme", str(readme), "--check"]).exit_code
        == 0
    )
