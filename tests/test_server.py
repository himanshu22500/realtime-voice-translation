from __future__ import annotations

import json
from contextlib import contextmanager

import fakeredis
import pytest
from fastapi.testclient import TestClient
from helpers import (
    FakeLLM,
    events,
    make_settings,
    recv,
    recv_until,
    speak,
    start,
    wait_ready,
)
from starlette.websockets import WebSocketDisconnect

from rvt.engines import factory
from rvt.engines.stub import StubMT, StubSTT, stub_engines
from rvt.llm import LLMError, LLMResult
from rvt.server import create_app
from rvt.session import RedisSessionStore

SUMMARY = LLMResult(text="", structured={"summary": "They asked for a refund."})


@contextmanager
def serve(
    *,
    engines=None,
    llm=None,
    store=None,
    warmup: bool = False,
    ready: bool = True,
    **settings_kw,
):
    app = create_app(
        make_settings(**settings_kw),
        engines=engines if engines is not None else stub_engines(),
        store=store,
        llm=llm if llm is not None else FakeLLM(SUMMARY),
        warmup=warmup,
    )
    with TestClient(app) as client:
        if ready:
            wait_ready(client)
        yield client


def finished(messages: list) -> dict[int, dict]:
    """turn → its final event (audio_end or turn_dropped)."""
    return {
        m["turn"]: m
        for m in events(messages)
        if m["type"] in ("audio_end", "turn_dropped")
    }


def collect_turns(ws, n: int, limit: int = 5000) -> list:
    out: list = []
    for _ in range(limit):
        out.append(recv(ws))
        if len(finished(out)) >= n:
            return out
    raise AssertionError(f"fewer than {n} turns finished: {events(out)}")


# --- HTTP --------------------------------------------------------------------------- #


def test_http_endpoints():
    with serve() as client:
        assert client.get("/healthz").json()["status"] == "ok"
        ready = client.get("/readyz").json()
        assert ready["ready"] is True and ready["sessions"] == 0
        assert ready["engines"] == {"stt": "stub", "mt": "stub", "tts": "stub"}
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "rvt_sessions_active" in metrics.text
        langs = client.get("/v1/languages").json()
        assert {"code": "es", "name": "Spanish"} in langs
        assert len(langs) == 7
        index = client.get("/")
        assert index.status_code == 200
        assert "text/html" in index.headers["content-type"]
        assert client.get("/static/app.js").status_code == 200


def test_not_ready_while_warming_up():
    engines = stub_engines(stt=StubSTT(delay_s=0.5))
    with serve(engines=engines, warmup=True, ready=False) as client:
        assert client.get("/readyz").status_code == 503
        with client.websocket_connect("/v1/stream") as ws:
            assert recv(ws) == {"type": "error", "message": "server warming up"}
            with pytest.raises(WebSocketDisconnect) as err:
                recv(ws)
            assert err.value.code == 1013
        assert wait_ready(client)["ready"]
        assert engines.stt.calls == 1  # warmup ran the model once


def test_engines_built_from_settings_when_not_given():
    app = create_app(make_settings(), llm=FakeLLM(SUMMARY), warmup=False)
    with TestClient(app) as client:
        assert wait_ready(client)["engines"]["stt"] == "stub"


def test_startup_error_reported(monkeypatch):
    def broken(settings, llm=None):
        raise RuntimeError("no GPU")

    monkeypatch.setattr(factory, "build_engines", broken)
    app = create_app(make_settings(), llm=FakeLLM(SUMMARY), warmup=False)
    with TestClient(app) as client:
        for _ in range(500):
            body = client.get("/readyz").json()
            if "error" in body:
                break
        assert body["error"] == "RuntimeError: no GPU"
        assert client.get("/readyz").status_code == 503


def test_default_llm_is_built_from_settings():
    # conftest points RVT_CLAUDE_BIN at a missing file: the app still starts.
    app = create_app(make_settings(), engines=stub_engines(), warmup=False)
    assert app.state.rvt.llm.model == "claude-opus-5-5"


def test_bad_llm_setting_means_no_llm():
    app = create_app(
        make_settings(llm_model="bogus"), engines=stub_engines(), warmup=False
    )
    assert app.state.rvt.llm is None


def test_cors():
    with serve(cors_origins="https://app.test") as client:
        resp = client.get("/healthz", headers={"Origin": "https://app.test"})
        assert resp.headers["access-control-allow-origin"] == "https://app.test"
        other = client.get("/healthz", headers={"Origin": "https://evil.test"})
        assert "access-control-allow-origin" not in other.headers


# --- auth --------------------------------------------------------------------------- #


def test_api_key_auth():
    with serve(api_keys="k1,k2", metrics_public=False) as client:
        assert client.get("/v1/languages").status_code == 401
        assert (
            client.get("/v1/languages", headers={"X-API-Key": "nope"}).status_code
            == 401
        )
        assert (
            client.get("/v1/languages", headers={"X-API-Key": "k1"}).status_code == 200
        )
        assert (
            client.get(
                "/v1/languages", headers={"Authorization": "Bearer k2"}
            ).status_code
            == 200
        )
        assert client.get("/v1/languages?api_key=k1").status_code == 200
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"X-API-Key": "k1"}).status_code == 200
        assert client.get("/healthz").status_code == 200  # probes stay open

        # Accepted, then closed with 1008, so the client sees why.
        with client.websocket_connect("/v1/stream") as ws:
            with pytest.raises(WebSocketDisconnect) as err:
                ws.receive_text()
        assert err.value.code == 1008
        with client.websocket_connect(
            "/v1/stream", headers={"Authorization": "Bearer wrong"}
        ) as ws:
            with pytest.raises(WebSocketDisconnect) as err:
                ws.receive_text()
        assert err.value.code == 1008

        for kwargs in (
            {"url": "/v1/stream", "headers": {"X-API-Key": "k1"}},
            {"url": "/v1/stream", "headers": {"Authorization": "Bearer k2"}},
            {"url": "/v1/stream?api_key=k2"},
        ):
            with client.websocket_connect(**kwargs) as ws:
                assert start(ws)["type"] == "ready"


def test_metrics_public_by_default_even_with_keys():
    with serve(api_keys="k1") as client:
        assert client.get("/metrics").status_code == 200


# --- WebSocket ---------------------------------------------------------------------- #


def test_websocket_happy_path():
    with serve() as client, client.websocket_connect("/v1/stream") as ws:
        ready = start(ws, session_id="s-happy", source_lang="en", target_lang="es")
        assert ready == {
            "type": "ready",
            "session_id": "s-happy",
            "source_lang": "en",
            "target_lang": "es",
            "input_sample_rate": 16000,
            "glossary": {},
        }
        speak(ws)
        got = recv_until(ws, "turn_metrics")
        kinds = []
        for m in got:
            kind = "bytes" if isinstance(m, bytes) else m["type"]
            if kind == "vad":
                kind = m["event"]
            if not (kind == "bytes" and kinds and kinds[-1] == "bytes"):
                kinds.append(kind)
        assert kinds == [
            "speech_start",
            "speech_end",
            "transcript",
            "translation",
            "audio_start",
            "bytes",
            "audio_end",
            "turn_metrics",
        ]
        evs = {m["type"]: m for m in events(got) if m["type"] != "vad"}
        assert evs["transcript"]["text"].startswith("speech of")
        assert evs["translation"]["text"].startswith("(es) speech of")
        assert evs["translation"]["target_lang"] == "es"
        assert evs["audio_start"] == {
            "type": "audio_start",
            "turn": 1,
            "sample_rate": 16000,
            "encoding": "pcm_s16le",
        }
        assert sum(len(m) for m in got if isinstance(m, bytes)) > 0
        timings = evs["turn_metrics"]["timings_ms"]
        assert timings["eos_to_first_audio"] > 0
        assert timings["speech_ms"] >= 100
        ws.send_text(json.dumps({"type": "ping"}))
        assert recv(ws) == {"type": "pong"}
        metrics = client.get("/metrics").text
        assert 'rvt_turns_total{outcome="completed"} 1.0' in metrics
        assert "rvt_sessions_active 1.0" in metrics
    # The session closed.
    assert "rvt_sessions_active 0.0" in client.get("/metrics").text


def test_live_config_switch_applies_to_next_turn():
    with serve() as client, client.websocket_connect("/v1/stream") as ws:
        start(ws)
        speak(ws)
        first = recv_until(ws, "translation")
        assert events(first)[-1]["target_lang"] == "es"
        recv_until(ws, "turn_metrics")
        ws.send_text(json.dumps({"type": "config", "target_lang": "DE"}))
        assert recv(ws) == {"type": "config", "source_lang": "en", "target_lang": "de"}
        speak(ws)
        translation = events(recv_until(ws, "translation"))[-1]
        assert translation["target_lang"] == "de"
        assert translation["text"].startswith("(de)")
        assert translation["turn"] == 2


def test_glossary_message():
    engines = stub_engines(stt=StubSTT(script=["Check the purchase order now."]))
    with serve(engines=engines) as client, client.websocket_connect("/v1/stream") as ws:
        start(ws)
        ws.send_text(
            json.dumps(
                {"type": "glossary", "terms": {" purchase order ": "orden de compra"}}
            )
        )
        assert recv(ws) == {
            "type": "glossary",
            "source_lang": "en",
            "target_lang": "es",
            "terms": {"purchase order": "orden de compra"},
        }
        speak(ws)
        translation = events(recv_until(ws, "translation"))[-1]
        assert "orden de compra" in translation["text"]
        assert translation["glossary"]["applied"] == ["purchase order"]
        assert translation["glossary"]["missed"] == []
        # A glossary for another pair doesn't touch the current one.
        ws.send_text(
            json.dumps(
                {
                    "type": "glossary",
                    "terms": {"invoice": "Rechnung"},
                    "target_lang": "de",
                }
            )
        )
        assert recv_until(ws, "glossary")[-1]["target_lang"] == "de"


def test_glossary_in_start_message():
    with serve() as client, client.websocket_connect("/v1/stream") as ws:
        ready = start(ws, glossary={"invoice": "factura"})
        assert ready["glossary"] == {"invoice": "factura"}


def test_end_turn_forces_the_turn_end():
    with serve() as client, client.websocket_connect("/v1/stream") as ws:
        start(ws)
        speak(ws, speech_s=0.4, trail_s=0.0)
        ws.send_text(json.dumps({"type": "end_turn"}))
        got = recv_until(ws, "turn_metrics")
        vad = [m["event"] for m in events(got) if m["type"] == "vad"]
        assert vad == ["speech_start", "speech_end"]
        # end_turn with nothing to end is a no-op.
        ws.send_text(json.dumps({"type": "end_turn"}))
        ws.send_text(json.dumps({"type": "ping"}))
        assert recv(ws) == {"type": "pong"}


def test_handover_summary_from_llm():
    llm = FakeLLM(SUMMARY)
    with serve(llm=llm) as client, client.websocket_connect("/v1/stream") as ws:
        start(ws)
        speak(ws)
        recv_until(ws, "turn_metrics")
        ws.send_text(json.dumps({"type": "ping"}))
        recv_until(ws, "pong")
        ws.send_text(json.dumps({"type": "handover", "language": "es"}))
        summary = recv_until(ws, "summary")[-1]
        assert summary == {
            "type": "summary",
            "text": "They asked for a refund.",
            "source": "llm",
            "turns": 1,
        }
        assert "in Spanish" in llm.calls[0]["prompt"]


def test_handover_falls_back_when_the_llm_fails():
    with serve(llm=FakeLLM(LLMError("down"))) as client:
        with client.websocket_connect("/v1/stream") as ws:
            start(ws)
            speak(ws)
            recv_until(ws, "turn_metrics")
            ws.send_text(json.dumps({"type": "ping"}))
            recv_until(ws, "pong")
            ws.send_text(json.dumps({"type": "handover"}))
            summary = recv_until(ws, "summary")[-1]
            assert summary["source"] == "extractive"
            assert summary["text"].startswith("1 turns")


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ("{not json", "invalid JSON"),
        ("[1, 2]", "invalid JSON"),
        (json.dumps({"type": "dance"}), "unknown type 'dance'"),
        (json.dumps({"type": "start"}), "start must be the first message"),
        (json.dumps({"type": "config", "target_lang": "xx"}), "unsupported language"),
        (
            json.dumps({"type": "glossary", "terms": ["a"]}),
            "glossary terms must be an object of strings",
        ),
        (
            json.dumps(
                {"type": "glossary", "terms": {str(i): "x" for i in range(501)}}
            ),
            "at most 500 glossary terms",
        ),
    ],
)
def test_bad_control_messages_get_an_error(message, error):
    with serve() as client, client.websocket_connect("/v1/stream") as ws:
        start(ws)
        ws.send_text(message)
        reply = recv(ws)
        assert reply["type"] == "error" and error in reply["message"]
        # The socket stays open.
        ws.send_text(json.dumps({"type": "ping"}))
        assert recv(ws) == {"type": "pong"}


def test_unknown_language_in_start_closes():
    with serve() as client, client.websocket_connect("/v1/stream") as ws:
        ws.send_text(json.dumps({"type": "start", "target_lang": "klingon"}))
        reply = recv(ws)
        assert reply["type"] == "error" and "unsupported language" in reply["message"]
        with pytest.raises(WebSocketDisconnect) as err:
            recv(ws)
        assert err.value.code == 1008


@pytest.mark.parametrize("first", [json.dumps({"type": "ping"}), "{bad json"])
def test_first_message_must_be_start(first):
    with serve() as client, client.websocket_connect("/v1/stream") as ws:
        ws.send_text(first)
        assert recv(ws) == {"type": "error", "message": "send start first"}
        with pytest.raises(WebSocketDisconnect) as err:
            recv(ws)
        assert err.value.code == 1008


def test_disconnect_before_start():
    with serve() as client:
        with client.websocket_connect("/v1/stream"):
            pass
        assert client.get("/readyz").json()["sessions"] == 0


def test_query_params_and_audio_before_start():
    with serve() as client:
        url = "/v1/stream?session_id=q1&source_lang=de&target_lang=fr"
        with client.websocket_connect(url) as ws:
            ws.send_bytes(b"\0\0" * 320)  # audio first: no start message
            ready = recv(ws)
            assert ready["type"] == "ready"
            assert (
                ready["session_id"],
                ready["source_lang"],
                ready["target_lang"],
            ) == (
                "q1",
                "de",
                "fr",
            )
            speak(ws)
            translation = events(recv_until(ws, "translation"))[-1]
            assert translation["source_lang"] == "de"
            assert translation["text"].startswith("(fr)")


def test_oversized_audio_message():
    with serve(max_message_bytes=640) as client:
        with client.websocket_connect("/v1/stream") as ws:
            start(ws)
            ws.send_bytes(b"\0" * 1280)
            assert recv(ws) == {"type": "error", "message": "audio message too large"}


def test_idle_timeout():
    with serve(idle_timeout_s=0.2) as client:
        with client.websocket_connect("/v1/stream") as ws:
            start(ws)
            assert recv(ws) == {"type": "error", "message": "idle timeout"}
            with pytest.raises(WebSocketDisconnect) as err:
                recv(ws)
            assert err.value.code == 1001


def test_max_sessions():
    with serve(max_sessions=1) as client:
        with client.websocket_connect("/v1/stream") as first:
            start(first)
            with client.websocket_connect("/v1/stream") as second:
                assert recv(second) == {"type": "error", "message": "server full"}
                with pytest.raises(WebSocketDisconnect) as err:
                    recv(second)
                assert err.value.code == 1013
            assert client.get("/readyz").json()["sessions"] == 1
        # Once the first leaves there's room again.
        with client.websocket_connect("/v1/stream") as third:
            assert start(third)["type"] == "ready"


def test_backpressure_sheds_turns():
    engines = stub_engines(stt=StubSTT(delay_s=0.4))
    with serve(engines=engines, max_queued_turns=1) as client:
        with client.websocket_connect("/v1/stream") as ws:
            start(ws)
            for _ in range(4):
                speak(ws, speech_s=0.3, trail_s=0.3)
            got = collect_turns(ws, 4)
            done = finished(got)
            reasons = [
                m.get("reason") for m in done.values() if m["type"] == "turn_dropped"
            ]
            assert "overloaded" in reasons
            assert any(m["type"] == "audio_end" for m in done.values())
        metrics = client.get("/metrics").text
        assert 'rvt_turns_total{outcome="shed"}' in metrics


def test_turn_timeout():
    engines = stub_engines(stt=StubSTT(delay_s=0.6))
    with serve(engines=engines, turn_timeout_s=0.2) as client:
        with client.websocket_connect("/v1/stream") as ws:
            start(ws)
            speak(ws)
            dropped = recv_until(ws, "turn_dropped")[-1]
            assert dropped == {"type": "turn_dropped", "turn": 1, "reason": "timeout"}


def test_failing_engine_drops_the_turn_and_session_survives():
    class Broken(StubMT):
        def translate(self, requests):
            raise ValueError("model exploded")

    engines = stub_engines(mt=Broken())
    with serve(engines=engines) as client, client.websocket_connect("/v1/stream") as ws:
        start(ws)
        speak(ws)
        dropped = recv_until(ws, "turn_dropped")[-1]
        assert dropped["reason"] == "error: model exploded"
        ws.send_text(json.dumps({"type": "ping"}))
        assert recv_until(ws, "pong")


def test_redis_session_resume_across_servers():
    redis_server = fakeredis.FakeServer()

    def redis_store():
        return RedisSessionStore(fakeredis.FakeAsyncRedis(server=redis_server))

    with serve(store=redis_store()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            start(
                ws,
                session_id="resume-me",
                source_lang="en",
                target_lang="de",
                glossary={"invoice": "Rechnung"},
            )
            speak(ws)
            recv_until(ws, "turn_metrics")
            ws.send_text(json.dumps({"type": "ping"}))
            recv_until(ws, "pong")

    llm = FakeLLM(SUMMARY)
    with serve(store=redis_store(), llm=llm) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ready = start(ws, session_id="resume-me")
            assert (ready["source_lang"], ready["target_lang"]) == ("en", "de")
            assert ready["glossary"] == {"invoice": "Rechnung"}
            ws.send_text(json.dumps({"type": "handover"}))
            summary = recv_until(ws, "summary")[-1]
            assert summary["turns"] == 1  # history from the first server
            assert "speech of" in llm.calls[0]["prompt"]
