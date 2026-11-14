"""Text-to-speech engines.

- ``PiperTTS``: Piper voices (VITS, ONNX) from ``rhasspy/piper-voices``. On an
  M5 the first audio chunk of a sentence is ready in ~50 ms (``rvt bench tts``).
  Voice licences vary per voice; see each voice's MODEL_CARD.
- ``SayTTS``: macOS ``say``. No download, every Mac has it, ~0.6-1 s per call
  (it writes a file). The fallback, and how test audio is generated.
- ``AutoTTS``: Piper when the language's voice is available, else ``say``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterator

from ..audio import float_to_pcm16, read_wav
from ..languages import get_language
from .base import AudioChunk

CHUNK_MS = 100


def _chunks(pcm: bytes, sample_rate: int) -> Iterator[AudioChunk]:
    step = sample_rate * CHUNK_MS // 1000 * 2
    for i in range(0, len(pcm), step):
        yield AudioChunk(pcm[i : i + step], sample_rate)


def piper_voice_files(voice: str) -> tuple[str, str]:
    """Paths of a voice's model and config inside ``rhasspy/piper-voices``."""
    lang_region, name, quality = voice.split("-", 2)
    family = lang_region.split("_")[0]
    base = f"{family}/{lang_region}/{name}/{quality}/{voice}"
    return f"{base}.onnx", f"{base}.onnx.json"


def download_piper_voice(voice: str) -> str:
    from huggingface_hub import hf_hub_download

    model, config = piper_voice_files(voice)
    hf_hub_download("rhasspy/piper-voices", config)
    return hf_hub_download("rhasspy/piper-voices", model)


class PiperTTS:
    name = "piper"

    def __init__(self, download: bool = True) -> None:
        self.download = download
        self._voices: dict[str, object] = {}
        self._lock = threading.Lock()

    def _voice(self, language: str):
        name = get_language(language).piper_voice
        with self._lock:
            if name not in self._voices:
                try:  # piper-tts >= 1.9 renamed the module
                    from piper_tts import PiperVoice
                except ImportError:
                    from piper import PiperVoice

                path = (
                    download_piper_voice(name)
                    if self.download
                    else _cached_piper_voice(name)
                )
                if path is None:
                    raise FileNotFoundError(f"piper voice {name} is not downloaded")
                self._voices[name] = PiperVoice.load(path)
            return self._voices[name]

    def has_voice(self, language: str) -> bool:
        try:
            name = get_language(language).piper_voice
        except ValueError:
            return False
        return name in self._voices or _cached_piper_voice(name) is not None

    def synthesize(self, text: str, language: str) -> Iterator[AudioChunk]:
        voice = self._voice(language)
        # Piper synthesizes sentence by sentence; each comes out as soon as
        # it's ready, then is cut into short chunks for the socket.
        for chunk in voice.synthesize(text):
            yield from _chunks(chunk.audio_int16_bytes, chunk.sample_rate)


def _cached_piper_voice(voice: str) -> str | None:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    model, config = piper_voice_files(voice)
    found = try_to_load_from_cache("rhasspy/piper-voices", model)
    has_config = try_to_load_from_cache("rhasspy/piper-voices", config)
    if isinstance(found, str) and isinstance(has_config, str):
        return found
    return None


class SayTTS:
    name = "say"

    def __init__(self, sample_rate: int = 22050, binary: str = "say") -> None:
        self.sample_rate = sample_rate
        self.binary = binary

    @staticmethod
    def available() -> bool:
        return shutil.which("say") is not None

    def render(self, text: str, language: str, sample_rate: int | None = None):
        """The whole utterance as float32 audio (used to make test audio)."""
        rate = sample_rate or self.sample_rate
        voice = get_language(language).say_voice
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="rvt-say-")
        os.close(fd)
        try:
            subprocess.run(
                [self.binary, "-v", voice, "-o", path, f"--data-format=LEI16@{rate}"],
                input=text.encode(),
                check=True,
                capture_output=True,
                timeout=60,
            )
            audio, got_rate = read_wav(path)
        finally:
            os.unlink(path)
        return audio, got_rate

    def synthesize(self, text: str, language: str) -> Iterator[AudioChunk]:
        audio, rate = self.render(text, language)
        yield from _chunks(float_to_pcm16(audio), rate)


class AutoTTS:
    """Piper for languages whose voice is downloaded, else ``say``."""

    name = "auto"

    def __init__(self) -> None:
        self.piper = PiperTTS(download=False)
        self.say = SayTTS()

    def synthesize(self, text: str, language: str) -> Iterator[AudioChunk]:
        engine = self.piper if self.piper.has_voice(language) else self.say
        yield from engine.synthesize(text, language)
