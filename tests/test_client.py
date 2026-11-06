"""`rvt.client.run_session` against a real uvicorn server on localhost."""

from __future__ import annotations

import socket
import threading
import time

import httpx
import numpy as np
import pytest
import uvicorn
from helpers import FakeLLM, make_settings, silence, tone, utterance

from rvt.client import UtteranceResult, run_session
from rvt.engines.stub import StubSTT, stub_engines
from rvt.llm import LLMResult
from rvt.server import create_app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_server():
    port = free_port()
    stt = StubSTT(
        script=["I need to check the purchase order.", "Thank you very much."]
    )
    llm = FakeLLM(LLMResult(text="", structured={"summary": "Checked an order."}))
    app = create_app(
        make_settings(api_keys="test-key"),
        engines=stub_engines(stt=stt),
        llm=llm,
        warmup=False,
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base}/readyz").status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(0.02)
    else:
        raise AssertionError("server did not start")
    yield f"ws://127.0.0.1:{port}/v1/stream", llm
    server.should_exit = True
    thread.join(timeout=10)


async def test_run_session_against_a_live_server(live_server):
    url, llm = live_server
    result = await run_session(
        url,
        [utterance(0.5, 0.1, 0.1), utterance(0.4, 0.1, 0.1)],
        glossary={"purchase order": "orden de compra"},
        references=["ref one", "ref two"],
        speed=8.0,
        gap_s=0.1,
        api_key="test-key",
        handover=True,
        session_id="client-test",
    )
    assert result.error == ""
    assert result.session_id == "client-test"
    first, second = result.utterances
    assert first.completed and second.completed
    assert first.reference == "ref one"
    assert first.transcript == "I need to check the purchase order."
    assert "orden de compra" in first.translation
    assert first.glossary["applied"] == ["purchase order"]
    assert second.transcript == "Thank you very much."
    for utt in (first, second):
        assert utt.turns and utt.dropped == []
        assert utt.latency_s is not None and 0 < utt.latency_s < 5
        assert utt.sample_rate == 16000 and len(utt.audio) > 0
        assert "eos_to_first_audio" in utt.server_timings[0]
        summary = utt.summary()
        assert summary["latency_ms"] == pytest.approx(utt.latency_s * 1000)
    assert result.summary["text"] == "Checked an order."
    assert result.summary["turns"] == 2
    assert len(llm.calls) == 1


async def test_run_session_silence_only(live_server):
    url, _ = live_server
    result = await run_session(
        url, [silence(0.2)], speed=8.0, gap_s=0.0, api_key="test-key"
    )
    assert result.error == ""
    (utt,) = result.utterances
    assert utt.turns == [] and not utt.completed and utt.latency_s is None


async def test_run_session_bad_key(live_server):
    url, _ = live_server
    result = await run_session(url, [tone(0.1)], api_key="wrong")
    assert result.error  # the handshake is refused
    assert result.utterances == []


async def test_run_session_server_error(live_server):
    url, _ = live_server
    result = await run_session(
        url, [np.zeros(10, dtype=np.float32)], target_lang="xx", api_key="test-key"
    )
    assert "unsupported language" in result.error


async def test_run_session_unreachable():
    result = await run_session(f"ws://127.0.0.1:{free_port()}/v1/stream", [tone(0.1)])
    assert result.error and result.utterances == []


def test_utterance_result_without_audio():
    utt = UtteranceResult(index=0)
    assert utt.latency_s is None
    assert utt.summary()["latency_ms"] is None
