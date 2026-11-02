"""Shared test helpers: synthetic audio, settings, a fake LLM, WebSocket I/O.

Speech for ``EnergyVAD`` is a loud tone (it treats -30 dBFS and louder as
speech); silence is zeros.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from starlette.websockets import WebSocketDisconnect

from rvt.audio import SAMPLE_RATE, float_to_pcm16
from rvt.config import Settings
from rvt.llm import LLMResult

FRAME_SAMPLES = 320  # 20 ms at 16 kHz
FRAME_BYTES = FRAME_SAMPLES * 2


def tone(seconds: float, freq: float = 440.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def utterance(
    speech_s: float = 0.6, lead_s: float = 0.2, trail_s: float = 0.4
) -> np.ndarray:
    return np.concatenate([silence(lead_s), tone(speech_s), silence(trail_s)])


def pcm(audio: np.ndarray) -> bytes:
    return float_to_pcm16(audio)


def frames(audio: np.ndarray, frame_samples: int = FRAME_SAMPLES) -> list[bytes]:
    data = pcm(audio)
    step = frame_samples * 2
    return [data[i : i + step] for i in range(0, len(data), step)]


def make_settings(**overrides: Any) -> Settings:
    """Settings for tests: stub engines, short turn-taking, no `.env`."""
    values: dict[str, Any] = {
        "vad_engine": "energy",
        "stt_engine": "stub",
        "mt_engine": "stub",
        "tts_engine": "stub",
        "hangover_ms": 200,
        "min_speech_ms": 100,
        "pre_roll_ms": 100,
        "llm_retries": 0,
        "shutdown_grace_s": 0,
        "otel_exporter": "none",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeLLM:
    """An LLMProvider that returns canned results (or raises them, if they're
    exceptions), in order; the last one repeats."""

    model = "fake-model"

    def __init__(self, *results: LLMResult | Exception) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult:
        self.calls.append({"prompt": prompt, "system": system, "schema": json_schema})
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(item, Exception):
            raise item
        return item


# --- TestClient WebSocket helpers --------------------------------------------------- #


def wait_ready(client, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        resp = client.get("/readyz")
        if resp.status_code == 200:
            return resp.json()
        if time.monotonic() > deadline:
            raise AssertionError(f"server never became ready: {resp.json()}")
        time.sleep(0.01)


def recv(ws) -> dict | bytes:
    """The next message: a parsed JSON event, or audio bytes."""
    message = ws.receive()
    if message["type"] == "websocket.close":
        raise WebSocketDisconnect(message.get("code", 1000), message.get("reason"))
    if message.get("text") is not None:
        return json.loads(message["text"])
    return message["bytes"]


def recv_until(ws, kind: str, *, limit: int = 2000, **match: Any) -> list:
    """Messages up to and including the first event of type ``kind`` whose
    fields equal ``match``."""
    out: list = []
    for _ in range(limit):
        msg = recv(ws)
        out.append(msg)
        if (
            isinstance(msg, dict)
            and msg.get("type") == kind
            and all(msg.get(k) == v for k, v in match.items())
        ):
            return out
    raise AssertionError(f"no {kind!r} event in {limit} messages")


def events(messages: list) -> list[dict]:
    return [m for m in messages if isinstance(m, dict)]


def speak(ws, speech_s: float = 0.5, trail_s: float = 0.4) -> None:
    """Stream a tone ("speech") then enough silence to end the turn."""
    for frame in frames(np.concatenate([tone(speech_s), silence(trail_s)])):
        ws.send_bytes(frame)


def start(ws, **fields: Any) -> dict:
    ws.send_text(json.dumps({"type": "start", **fields}))
    ready = recv(ws)
    assert isinstance(ready, dict) and ready["type"] == "ready", ready
    return ready
