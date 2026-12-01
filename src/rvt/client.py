"""A WebSocket client that plays utterances into the server like a microphone
and measures what comes back. The load test and the eval both use it.

Latency is measured on the client's own clock: from the moment it sent the
frame holding the last speech sample of an utterance to the moment the first
translated audio byte for it arrived. That includes endpointing, queueing,
every model and the network, which is what a listener experiences.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import websockets

from .audio import SAMPLE_RATE, float_to_pcm16, speech_bounds

FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000


@dataclass
class UtteranceResult:
    index: int
    reference: str = ""  # what was said (if known), for the eval
    turns: list[int] = field(default_factory=list)
    transcript: str = ""
    translation: str = ""
    speech_end_sent: float | None = None  # perf_counter
    first_audio_at: float | None = None
    done_at: float | None = None
    audio: bytearray = field(default_factory=bytearray)
    audio_bytes: int = 0
    sample_rate: int = 0
    server_timings: list[dict[str, float]] = field(default_factory=list)
    glossary: dict[str, list[str]] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    completed: bool = False

    @property
    def latency_s(self) -> float | None:
        if self.speech_end_sent is None or self.first_audio_at is None:
            return None
        return self.first_audio_at - self.speech_end_sent

    def summary(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "turns": self.turns,
            "completed": self.completed,
            "latency_ms": None if self.latency_s is None else self.latency_s * 1000,
            "transcript": self.transcript,
            "translation": self.translation,
            "reference": self.reference,
            "server_timings": self.server_timings,
            "glossary": self.glossary,
            "dropped": self.dropped,
        }


@dataclass
class SessionResult:
    session_id: str = ""
    utterances: list[UtteranceResult] = field(default_factory=list)
    error: str = ""
    summary: dict[str, Any] | None = None


class _Tracker:
    """Routes server events to the utterance being played."""

    def __init__(self, keep_audio: bool = True) -> None:
        self.keep_audio = keep_audio
        self.current: UtteranceResult | None = None
        self.by_turn: dict[int, UtteranceResult] = {}
        self.open_turns: set[int] = set()
        self.audio_turn: int | None = None
        self.idle = asyncio.Event()
        self.idle.set()
        self.summary: asyncio.Future | None = None
        self.ready: asyncio.Future | None = None

    def _close_turn(self, turn: int) -> None:
        self.open_turns.discard(turn)
        utt = self.by_turn.get(turn)
        if utt is not None and not any(t in self.open_turns for t in utt.turns):
            utt.done_at = time.perf_counter()
            utt.completed = bool(utt.translation) or not utt.dropped
        if not self.open_turns:
            self.idle.set()

    def on_text(self, msg: dict) -> None:
        kind = msg.get("type")
        turn: Any = msg.get("turn")
        utt = self.by_turn.get(turn) if turn is not None else None
        if kind == "ready" and self.ready and not self.ready.done():
            self.ready.set_result(msg)
        elif kind == "vad" and msg.get("event") == "speech_start":
            if self.current is not None:
                self.current.turns.append(turn)
                self.by_turn[turn] = self.current
                self.open_turns.add(turn)
                self.idle.clear()
        elif kind == "vad" and msg.get("event") == "speech_end":
            if turn not in self.by_turn and self.current is not None:
                self.current.turns.append(turn)
                self.by_turn[turn] = self.current
                self.open_turns.add(turn)
                self.idle.clear()
        elif kind == "transcript" and utt:
            utt.transcript = f"{utt.transcript} {msg['text']}".strip()
        elif kind == "translation" and utt:
            utt.translation = f"{utt.translation} {msg['text']}".strip()
            for key, terms in (msg.get("glossary") or {}).items():
                utt.glossary.setdefault(key, []).extend(terms)
        elif kind == "audio_start" and utt:
            self.audio_turn = turn
            utt.sample_rate = msg.get("sample_rate", 0)
        elif kind == "audio_end":
            self.audio_turn = None
            if turn is not None:
                self._close_turn(turn)
        elif kind == "turn_dropped":
            if utt:
                utt.dropped.append(str(msg.get("reason")))
            if turn is not None:
                self._close_turn(turn)
        elif kind == "turn_metrics" and utt:
            utt.server_timings.append(msg.get("timings_ms") or {})
        elif kind == "summary" and self.summary and not self.summary.done():
            self.summary.set_result(msg)

    def on_audio(self, data: bytes) -> None:
        if self.audio_turn is None:
            return
        utt = self.by_turn.get(self.audio_turn)
        if utt is None:
            return
        # The turn that holds the end of speech is the utterance's last one.
        if utt.first_audio_at is None and self.audio_turn == max(utt.turns):
            utt.first_audio_at = time.perf_counter()
        utt.audio_bytes += len(data)
        if self.keep_audio:
            utt.audio.extend(data)


async def run_session(
    url: str,
    utterances: list[np.ndarray],
    *,
    source_lang: str = "en",
    target_lang: str = "es",
    glossary: dict[str, str] | None = None,
    references: list[str] | None = None,
    speed: float = 1.0,
    turn_timeout_s: float = 30.0,
    gap_s: float = 0.3,
    start_timeout_s: float = 3.0,
    api_key: str = "",
    handover: bool = False,
    session_id: str = "",
    keep_audio: bool = True,
) -> SessionResult:
    """Stream each utterance (16 kHz float32) at ``speed``× real time, keep
    streaming silence until its turns complete, then pause ``gap_s`` and go
    on. ``speed`` > 1 is for evals; latency is only meaningful at 1.
    ``start_timeout_s``: how long after an utterance to wait for the VAD to
    report speech before moving on (raise it when the server lags behind)."""
    result = SessionResult()
    tracker = _Tracker(keep_audio)
    loop = asyncio.get_running_loop()
    tracker.ready = loop.create_future()
    headers = {"X-API-Key": api_key} if api_key else None
    silence = float_to_pcm16(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    frame_s = FRAME_MS / 1000 / speed
    try:
        async with websockets.connect(
            url, additional_headers=headers, max_size=None, open_timeout=30
        ) as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "start",
                        "source_lang": source_lang,
                        "target_lang": target_lang,
                        "glossary": glossary or {},
                        **({"session_id": session_id} if session_id else {}),
                    }
                )
            )

            async def receive() -> None:
                async for message in ws:
                    if isinstance(message, bytes):
                        tracker.on_audio(message)
                    else:
                        msg = json.loads(message)
                        if msg.get("type") == "error":
                            result.error = msg.get("message", "")
                            if tracker.ready and not tracker.ready.done():
                                tracker.ready.set_exception(RuntimeError(result.error))
                        tracker.on_text(msg)

            async def receive_until_closed() -> None:
                # A server-side close ends the receiver quietly, and doesn't
                # leave run_session waiting 60 s for a `ready` that won't come.
                try:
                    await receive()
                except websockets.ConnectionClosed as exc:
                    if tracker.ready and not tracker.ready.done():
                        tracker.ready.set_exception(RuntimeError(f"closed: {exc}"))

            receiver = asyncio.create_task(receive_until_closed())
            ready = await asyncio.wait_for(tracker.ready, 60)
            result.session_id = ready["session_id"]
            next_at = time.perf_counter()

            async def send_frame(frame: bytes) -> None:
                nonlocal next_at
                await ws.send(frame)
                next_at += frame_s
                delay = next_at - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    next_at = time.perf_counter()  # fell behind: don't burst

            for index, audio in enumerate(utterances):
                utt = UtteranceResult(index=index)
                if references:
                    utt.reference = references[index]
                result.utterances.append(utt)
                tracker.current = utt
                _, speech_end = speech_bounds(audio, SAMPLE_RATE)
                n_frames = -(-len(audio) // FRAME_SAMPLES)
                padded = np.zeros(n_frames * FRAME_SAMPLES, dtype=np.float32)
                padded[: len(audio)] = audio
                pcm = float_to_pcm16(padded)
                last_speech_frame = max(0, (speech_end - 1) // FRAME_SAMPLES)
                for i in range(n_frames):
                    await send_frame(pcm[i * 640 : (i + 1) * 640])
                    if i == last_speech_frame:
                        utt.speech_end_sent = time.perf_counter()
                # Silence until the server has answered every turn it heard.
                deadline = time.perf_counter() + turn_timeout_s
                waited_for_start = time.perf_counter() + start_timeout_s
                while time.perf_counter() < deadline:
                    if utt.turns and tracker.idle.is_set():
                        break
                    if not utt.turns and time.perf_counter() > waited_for_start:
                        break  # the VAD never heard speech in it
                    await send_frame(silence)
                tracker.current = None
                for _ in range(int(gap_s / (FRAME_MS / 1000))):
                    await send_frame(silence)
            if handover:
                tracker.summary = loop.create_future()
                await ws.send(json.dumps({"type": "handover"}))
                result.summary = await asyncio.wait_for(tracker.summary, 300)
            receiver.cancel()
    except Exception as exc:  # recorded, so one bad session doesn't stop a run
        result.error = result.error or f"{type(exc).__name__}: {exc}"
    return result
