"""Test audio for the speech loop: each source sentence spoken by macOS
``say`` at 16 kHz, plus a phone-channel copy (8 kHz, 300-3400 Hz, μ-law,
line noise; ``rvt.audio.phone_channel``). Cached on disk by sentence id."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..audio import SAMPLE_RATE, phone_channel, read_wav, resample, write_wav

DEFAULT_DIR = Path("data/eval/audio")

# (text, language, sample_rate) → (audio, rate)
Renderer = Callable[[str, str, int], tuple[np.ndarray, int]]


def _say(text: str, language: str, sample_rate: int) -> tuple[np.ndarray, int]:
    from ..engines.tts import SayTTS

    return SayTTS().render(text, language, sample_rate)


def _write_atomic(path: Path, audio: np.ndarray, rate: int) -> None:
    """Write then rename, so a reader never sees half a file."""
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.wav")
    write_wav(tmp, audio, rate)
    os.replace(tmp, path)


def audio_path(directory: Path, language: str, condition: str, sid: int) -> Path:
    folder = language if condition == "clean" else f"{language}-{condition}"
    return directory / folder / f"{sid}.wav"


def ensure_audio(
    texts: dict[int, str],
    language: str,
    condition: str = "clean",
    *,
    directory: Path = DEFAULT_DIR,
    workers: int = 4,
    render: Renderer = _say,
) -> dict[int, Path]:
    """One WAV per sentence id, generated only if missing. ``condition`` is
    ``clean`` or ``phone`` (made from the clean file)."""
    if condition not in ("clean", "phone"):
        raise ValueError(f"unknown condition {condition!r}")

    def make(sid: int) -> Path:
        path = audio_path(directory, language, condition, sid)
        if path.exists():
            return path
        if condition == "phone":
            clean = ensure_audio(
                {sid: texts[sid]},
                language,
                "clean",
                directory=directory,
                workers=1,
                render=render,
            )[sid]
            audio, rate = read_wav(clean)
            _write_atomic(path, phone_channel(audio, rate), rate)
            return path
        audio, rate = render(texts[sid], language, SAMPLE_RATE)
        if rate != SAMPLE_RATE:
            audio = resample(audio, rate, SAMPLE_RATE)
        _write_atomic(path, audio, SAMPLE_RATE)
        return path

    ids = sorted(texts)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        paths = list(pool.map(make, ids))
    return dict(zip(ids, paths, strict=True))
