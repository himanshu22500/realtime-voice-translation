"""Turn-taking: decide from per-frame speech probabilities when a turn starts
and when it has ended.

The trade-off lives in ``hangover_ms``: the silence a speaker must leave
before the turn is considered over. Too short and a breath mid-sentence cuts
them off; too long and the latency budget is spent waiting. Everything here
counts in samples (stream time), so it behaves the same whether audio arrives
in real time or faster; wall-clock times are only recorded for latency.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .audio import BYTES_PER_SAMPLE, SAMPLE_RATE


@dataclass(frozen=True)
class SpeechStart:
    turn: int


@dataclass(frozen=True)
class TurnEnd:
    turn: int
    pcm: bytes  # pre-roll + speech + a short tail, 16 kHz PCM16
    speech_ms: float
    # perf_counter() when the last speech frame arrived: "end of speech"
    speech_end_at: float
    # perf_counter() when the turn end was decided
    endpoint_at: float
    forced: bool = False  # cut by max_turn_ms or an explicit end_turn


@dataclass(frozen=True)
class EndpointConfig:
    threshold: float = 0.5
    min_speech_ms: int = 250
    hangover_ms: int = 500
    pre_roll_ms: int = 200
    max_turn_ms: int = 15000
    tail_ms: int = 150  # silence kept after the last speech frame


class Endpointer:
    def __init__(self, frame_samples: int, config: EndpointConfig | None = None):
        self.cfg = config or EndpointConfig()
        self.frame_samples = frame_samples
        self.frame_ms = frame_samples * 1000 / SAMPLE_RATE
        # Hysteresis: once speaking, a lower probability still counts as
        # speech (Silero's recommended threshold - 0.15).
        self.stay_threshold = max(0.05, self.cfg.threshold - 0.15)
        self._pre_roll: deque[bytes] = deque(
            maxlen=max(1, round(self.cfg.pre_roll_ms / self.frame_ms))
        )
        self.next_turn = 1
        self._reset_turn()

    def _reset_turn(self) -> None:
        self.in_turn = False
        self.confirmed = False  # enough speech to count as a turn
        self._frames: list[bytes] = []
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._last_voiced_index = -1  # index in _frames
        self._last_voiced_at = 0.0

    def push(self, frame: bytes, prob: float, now: float) -> list[object]:
        """Feed one frame and its speech probability; returns the events it
        caused (``SpeechStart``, ``TurnEnd``)."""
        events: list[object] = []
        if not self.in_turn:
            if prob >= self.cfg.threshold:
                self.in_turn = True
                self._frames = list(self._pre_roll)
                self._pre_roll.clear()
            else:
                self._pre_roll.append(frame)
                return events

        self._frames.append(frame)
        voiced = prob >= (self.stay_threshold if self.confirmed else self.cfg.threshold)
        if voiced:
            self._voiced_ms += self.frame_ms
            self._silence_ms = 0.0
            self._last_voiced_index = len(self._frames) - 1
            self._last_voiced_at = now
            if not self.confirmed and self._voiced_ms >= self.cfg.min_speech_ms:
                self.confirmed = True
                events.append(SpeechStart(self.next_turn))
        else:
            self._silence_ms += self.frame_ms

        if self._silence_ms >= self.cfg.hangover_ms:
            if self.confirmed:
                events.append(self._finish(now, forced=False))
            else:  # a click or a cough: drop it, keep its tail as pre-roll
                tail = self._frames[-(self._pre_roll.maxlen or 0) :]
                self._reset_turn()
                self._pre_roll.extend(tail)
        elif (
            self.confirmed and len(self._frames) * self.frame_ms >= self.cfg.max_turn_ms
        ):
            events.append(self._finish(now, forced=True))
        return events

    def force_end(self, now: float) -> TurnEnd | None:
        """End the current turn now (push-to-talk release), if it has speech."""
        if self.in_turn and self.confirmed:
            return self._finish(now, forced=True)
        return None

    def _finish(self, now: float, *, forced: bool) -> TurnEnd:
        tail_frames = round(self.cfg.tail_ms / self.frame_ms)
        keep = self._frames[: self._last_voiced_index + 1 + tail_frames]
        pcm = b"".join(keep)
        turn = TurnEnd(
            turn=self.next_turn,
            pcm=pcm,
            speech_ms=self._voiced_ms,
            speech_end_at=self._last_voiced_at,
            endpoint_at=now,
            forced=forced,
        )
        self.next_turn += 1
        self._reset_turn()
        return turn

    @staticmethod
    def samples(pcm: bytes) -> int:
        return len(pcm) // BYTES_PER_SAMPLE
