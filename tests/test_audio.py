from __future__ import annotations

import wave

import numpy as np
import pytest
from helpers import silence, tone

from rvt.audio import (
    SAMPLE_RATE,
    Reframer,
    duration_s,
    float_to_pcm16,
    pcm16_to_float,
    phone_channel,
    read_wav,
    resample,
    speech_bounds,
    write_wav,
)


def _band_energy(audio: np.ndarray, rate: int, lo: float, hi: float) -> float:
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / rate)
    return float(spectrum[(freqs >= lo) & (freqs <= hi)].sum())


def test_pcm_round_trip():
    audio = np.linspace(-0.9, 0.9, 1000).astype(np.float32)
    data = float_to_pcm16(audio)
    assert len(data) == 2000
    back = pcm16_to_float(data)
    assert back.dtype == np.float32
    assert np.max(np.abs(back - audio)) < 2 / 32767


def test_float_to_pcm16_clips():
    back = pcm16_to_float(float_to_pcm16(np.array([2.0, -2.0], dtype=np.float32)))
    assert back[0] == pytest.approx(32767 / 32768)
    assert back[1] == pytest.approx(-32767 / 32768)


def test_duration_s():
    assert duration_s(b"\0\0" * SAMPLE_RATE) == 1.0
    assert duration_s(b"\0\0" * 22050, 22050) == 1.0


def test_reframer_cuts_any_chunking_into_exact_frames():
    r = Reframer(320)
    stream = bytes(range(256)) * 10  # 2560 bytes = 4 frames of 640
    out = list(r.push(stream[:1000]))
    assert [len(f) for f in out] == [640]
    out += list(r.push(stream[1000:1100]))
    assert len(out) == 1  # 460 bytes buffered, not enough
    out += list(r.push(stream[1100:]))
    assert len(out) == 4
    assert b"".join(out) == stream


def test_wav_write_read_round_trip(tmp_path):
    audio = tone(0.25)
    path = tmp_path / "sub" / "a.wav"
    write_wav(path, audio, SAMPLE_RATE)
    back, rate = read_wav(path)
    assert rate == SAMPLE_RATE
    assert len(back) == len(audio)
    assert np.max(np.abs(back - audio)) < 2 / 32767


def test_write_wav_accepts_bytes(tmp_path):
    data = float_to_pcm16(tone(0.1))
    write_wav(tmp_path / "b.wav", data, 22050)
    back, rate = read_wav(tmp_path / "b.wav")
    assert rate == 22050
    assert np.array_equal(back, pcm16_to_float(data))


def test_read_wav_downmixes_stereo(tmp_path):
    left = np.full(100, 0.5, dtype=np.float32)
    right = np.zeros(100, dtype=np.float32)
    inter = np.stack([left, right], axis=1).reshape(-1)
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(float_to_pcm16(inter))
    mono, rate = read_wav(path)
    assert rate == 8000 and mono.shape == (100,)
    assert np.allclose(mono, 0.25, atol=1e-3)


def test_read_wav_rejects_non_pcm16(tmp_path):
    path = tmp_path / "u8.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b"\x80" * 10)
    with pytest.raises(ValueError, match="16-bit"):
        read_wav(path)


@pytest.mark.parametrize(
    ("n", "src", "dst", "expected"),
    [
        (16000, 16000, 8000, 8000),
        (8000, 8000, 16000, 16000),
        (16000, 16000, 22050, 22050),
    ],
)
def test_resample_length(n, src, dst, expected):
    out = resample(np.zeros(n, dtype=np.float32), src, dst)
    assert len(out) == expected
    assert out.dtype == np.float32


def test_resample_same_rate_and_empty():
    audio = np.arange(5, dtype=np.float64)
    same = resample(audio, 16000, 16000)
    assert same.dtype == np.float32 and np.array_equal(same, audio)
    assert len(resample(np.zeros(0), 16000, 8000)) == 0


def test_resample_keeps_a_tone():
    out = resample(tone(1.0, freq=440, amp=0.5), 16000, 8000)
    peak = np.fft.rfftfreq(len(out), 1 / 8000)[np.argmax(np.abs(np.fft.rfft(out)))]
    assert abs(peak - 440) < 2
    assert np.max(np.abs(out)) == pytest.approx(0.5, abs=0.02)


def test_phone_channel_shape_and_bandwidth():
    low = tone(1.0, freq=1000, amp=0.3)
    high = tone(1.0, freq=6000, amp=0.3)
    out_low = phone_channel(low)
    out_high = phone_channel(high)
    assert out_low.shape == low.shape and out_low.dtype == np.float32
    # In-band speech survives; 6 kHz is far above the 3.4 kHz phone band.
    assert _band_energy(out_low, SAMPLE_RATE, 900, 1100) > 0.5 * _band_energy(
        low, SAMPLE_RATE, 900, 1100
    )
    assert np.sum(out_high**2) < 0.01 * np.sum(high**2)
    assert _band_energy(out_low, SAMPLE_RATE, 4100, 8000) < 1e-3 * _band_energy(
        out_low, SAMPLE_RATE, 0, 8000
    )
    # Deterministic, so eval runs compare.
    assert np.array_equal(out_low, phone_channel(low))


def test_speech_bounds_finds_the_loud_part():
    audio = np.concatenate([silence(0.5), tone(0.5), silence(0.5)])
    start, end = speech_bounds(audio, SAMPLE_RATE)
    assert abs(start - 8000) <= 160
    assert abs(end - 16000) <= 160


def test_speech_bounds_silence_and_short():
    assert speech_bounds(silence(1.0), SAMPLE_RATE) == (0, 0)
    short = np.zeros(50, dtype=np.float32)
    assert speech_bounds(short, SAMPLE_RATE) == (0, 50)
