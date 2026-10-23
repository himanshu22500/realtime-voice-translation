"""Deterministic engines with no models: the offline test suite and a
`--stub` server use these. EnergyVAD is also a real (if naive) option."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Iterator

import numpy as np

from ..audio import float_to_pcm16, pcm16_to_float
from .base import AudioChunk, Engines, MTRequest, Transcript


class EnergyVAD:
    """Loudness as speech probability: -50 dBFS → 0, -30 dBFS → 1."""

    frame_samples = 320  # 20 ms

    def __init__(self, floor_db: float = -50.0, ceil_db: float = -30.0) -> None:
        self.floor_db, self.ceil_db = floor_db, ceil_db

    def speech_prob(self, frame: bytes) -> float:
        audio = pcm16_to_float(frame)
        rms = math.sqrt(float(np.mean(audio**2)) + 1e-12)
        db = 20 * math.log10(rms)
        return min(1.0, max(0.0, (db - self.floor_db) / (self.ceil_db - self.floor_db)))


class StubSTT:
    """Returns scripted transcripts in order (cycling), or
    ``"speech of N.N seconds"`` when there's no script."""

    name = "stub"

    def __init__(
        self,
        script: list[str] | None = None,
        delay_s: float = 0.0,
        fn: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        self.script, self.delay_s, self.fn = script or [], delay_s, fn
        self.calls = 0

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        time.sleep(self.delay_s)
        if self.fn is not None:
            text = self.fn(audio)
        elif self.script:
            text = self.script[self.calls % len(self.script)]
        else:
            text = f"speech of {len(audio) / 16000:.1f} seconds"
        self.calls += 1
        return Transcript(text=text, language=language or "en")


class StubMT:
    """Word-by-word dictionary 'translation'. Unknown words are kept, so
    placeholders like ``[T0]`` survive, the way NLLB keeps them."""

    name = "stub"
    native_glossary = False

    def __init__(
        self, dictionary: dict[str, str] | None = None, delay_s: float = 0.0
    ) -> None:
        self.dictionary = {k.lower(): v for k, v in (dictionary or {}).items()}
        self.delay_s = delay_s
        self.batches: list[int] = []

    def translate(self, requests: list[MTRequest]) -> list[str]:
        time.sleep(self.delay_s)
        self.batches.append(len(requests))
        out = []
        for req in requests:
            words = re.findall(
                r"\[\s*T\d+\s*\]|\d+(?:[.,]\d+)?|[\w'-]+|[^\w\s]", req.text
            )
            mapped = [self.dictionary.get(w.lower(), w) for w in words]
            text = " ".join(mapped)
            text = re.sub(r"\s+([.,!?;:])", r"\1", text)
            out.append(text if self.dictionary else f"({req.target_lang}) {text}")
        return out


class StubTTS:
    """A 440 Hz tone, 60 ms per character (max 3 s), in 100 ms chunks."""

    name = "stub"

    def __init__(self, sample_rate: int = 16000, delay_s: float = 0.0) -> None:
        self.sample_rate, self.delay_s = sample_rate, delay_s

    def synthesize(self, text: str, language: str) -> Iterator[AudioChunk]:
        time.sleep(self.delay_s)
        seconds = min(3.0, 0.06 * max(1, len(text)))
        t = np.arange(int(seconds * self.sample_rate)) / self.sample_rate
        pcm = float_to_pcm16(0.2 * np.sin(2 * np.pi * 440 * t))
        step = self.sample_rate // 10 * 2
        for i in range(0, len(pcm), step):
            yield AudioChunk(pcm[i : i + step], self.sample_rate)


def stub_engines(
    stt: StubSTT | None = None,
    mt: StubMT | None = None,
    tts: StubTTS | None = None,
) -> Engines:
    return Engines(
        new_vad=EnergyVAD, stt=stt or StubSTT(), mt=mt or StubMT(), tts=tts or StubTTS()
    )
