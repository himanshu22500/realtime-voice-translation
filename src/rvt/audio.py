"""PCM helpers: conversion, framing, WAV files, resampling, a phone channel."""

from __future__ import annotations

import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000  # what the server takes in, and what Whisper wants
BYTES_PER_SAMPLE = 2  # PCM16


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def duration_s(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> float:
    return len(pcm) / BYTES_PER_SAMPLE / sample_rate


class Reframer:
    """Cuts an arbitrary byte stream into fixed-size frames.

    Clients send whatever chunk size their audio stack produces; VADs want
    exact frames (Silero: 512 samples, WebRTC: 10/20/30 ms)."""

    def __init__(self, frame_samples: int) -> None:
        self.frame_bytes = frame_samples * BYTES_PER_SAMPLE
        self._buf = bytearray()

    def push(self, data: bytes) -> Iterator[bytes]:
        self._buf.extend(data)
        while len(self._buf) >= self.frame_bytes:
            frame = bytes(self._buf[: self.frame_bytes])
            del self._buf[: self.frame_bytes]
            yield frame


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Mono float32 samples and the sample rate (PCM16 WAV only)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        frames = w.readframes(w.getnframes())
        rate, channels = w.getframerate(), w.getnchannels()
    audio = pcm16_to_float(frames)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def write_wav(path: str | Path, audio: np.ndarray | bytes, sample_rate: int) -> None:
    pcm = audio if isinstance(audio, bytes) else float_to_pcm16(audio)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Band-limited resampling by FFT. Fine for whole utterances, which is how
    it's used here (files and TTS output), not for streaming."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = int(round(len(audio) * dst_rate / src_rate))
    spectrum = np.fft.rfft(audio)
    n_bins = n_out // 2 + 1
    if n_bins <= len(spectrum):
        spectrum = spectrum[:n_bins]
    else:
        spectrum = np.concatenate([spectrum, np.zeros(n_bins - len(spectrum))])
    out = np.fft.irfft(spectrum, n_out) * (n_out / len(audio))
    return out.astype(np.float32)


def _mu_law(audio: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """G.711 μ-law encode/decode round trip, quantised to 8 bits."""
    compressed = np.sign(audio) * np.log1p(mu * np.abs(audio)) / np.log1p(mu)
    quantised = np.round((compressed + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(quantised) * ((1 + mu) ** np.abs(quantised) - 1) / mu


def phone_channel(
    audio: np.ndarray, sample_rate: int = SAMPLE_RATE, noise_db: float = -45.0
) -> np.ndarray:
    """What a phone call does to speech: 8 kHz, 300-3400 Hz band, μ-law, line
    noise. Returns audio at the original rate (as a gateway would upsample)."""
    narrow = resample(audio, sample_rate, 8000)
    spectrum = np.fft.rfft(narrow)
    freqs = np.fft.rfftfreq(len(narrow), 1 / 8000)
    spectrum[(freqs < 300) | (freqs > 3400)] = 0
    narrow = np.fft.irfft(spectrum, len(narrow)).astype(np.float32)
    rng = np.random.default_rng(0)  # deterministic, so eval runs compare
    narrow = narrow + rng.normal(0, 10 ** (noise_db / 20), len(narrow))
    narrow = _mu_law(np.clip(narrow, -1, 1))
    return resample(narrow.astype(np.float32), 8000, sample_rate)


def speech_bounds(
    audio: np.ndarray, sample_rate: int, threshold_db: float = -40.0
) -> tuple[int, int]:
    """First and last sample of the loud part (10 ms RMS windows). Used to find
    where speech ends in a test file, for client-side latency."""
    win = max(1, sample_rate // 100)
    n = len(audio) // win
    if n == 0:
        return 0, len(audio)
    rms = np.sqrt(np.mean(audio[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(20 * np.log10(rms) > threshold_db)[0]
    if len(loud) == 0:
        return 0, 0
    return int(loud[0] * win), int((loud[-1] + 1) * win)
