"""The engine interfaces. Real engines live next to this file; stub.py has
deterministic fakes for the offline test suite.

Engine calls are blocking (model inference). The pipeline runs them on a
thread pool per stage, so these methods are plain functions, not coroutines.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str  # ISO 639-1 code, detected or given
    engine: str = ""  # which engine decoded it, when the STT has several


@dataclass(frozen=True)
class MTRequest:
    text: str
    source_lang: str  # ISO 639-1
    target_lang: str
    # Only engines with `native_glossary` read this; for the others the
    # pipeline enforces the glossary itself (placeholders, see glossary.py).
    glossary: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes  # PCM16 little-endian mono
    sample_rate: int


class VAD(Protocol):
    """Speech probability per fixed-size 16 kHz frame. Stateful: one per
    session (``Engines.new_vad``)."""

    frame_samples: int

    def speech_prob(self, frame: bytes) -> float: ...


class STT(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        """16 kHz float32 mono. ``language`` None: detect it."""
        ...


class Translator(Protocol):
    name: str
    native_glossary: bool

    def translate(self, requests: list[MTRequest]) -> list[str]:
        """One call for a batch; requests may mix language pairs."""
        ...


class TTS(Protocol):
    name: str

    def synthesize(self, text: str, language: str) -> Iterator[AudioChunk]: ...


@dataclass
class Engines:
    new_vad: Callable[[], VAD]
    stt: STT
    mt: Translator
    tts: TTS

    def warmup(self, languages: tuple[str, ...] = ("en", "es")) -> None:
        """Load models and run each once, so the first real turn isn't slow."""
        self.new_vad().speech_prob(b"\0\0" * self.new_vad().frame_samples)
        silence = np.zeros(16000, dtype=np.float32)
        warm = getattr(self.stt, "warmup", None)
        if warm is not None:  # an STT with several engines warms each one
            warm(silence, languages[0])
        else:
            self.stt.transcribe(silence, languages[0])
        self.mt.translate([MTRequest("Hello.", languages[0], languages[1])])
        for _ in self.tts.synthesize("Hello.", languages[1]):
            pass
