"""The real engines, once each, plus one full loop through the server.

Deselected by default; run with ``uv run pytest -m integration`` after
``uv sync --extra models`` (and ``--extra mlx`` on Apple Silicon). Models are
downloaded on first use (Hugging Face cache, Silero into ``models/``). Each
test skips cleanly when its package (or macOS ``say``) isn't available.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import FakeLLM, make_settings, recv_until, start, wait_ready

from rvt.audio import SAMPLE_RATE, float_to_pcm16, pcm16_to_float
from rvt.languages import get_language
from rvt.llm import LLMResult

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO / "models"
SPANISH_WORDS = ("hola", "cómo", "como", "estás", "estas", "está", "hoy", "usted")


def need(*modules: str) -> None:
    for name in modules:
        pytest.importorskip(name)


def need_say() -> None:
    if sys.platform != "darwin" or shutil.which("say") is None:
        pytest.skip("macOS `say` is needed to make test speech")


@pytest.fixture(scope="module")
def english_speech() -> np.ndarray:
    need_say()
    from rvt.engines.tts import SayTTS

    audio, rate = SayTTS().render("Hello, how are you today?", "en", SAMPLE_RATE)
    assert rate == SAMPLE_RATE
    return audio


def make_stt():
    from rvt.engines import stt

    if importlib.util.find_spec("mlx_whisper") is not None:
        return stt.MlxWhisperSTT("small")
    need("faster_whisper")
    return stt.FasterWhisperSTT("small")


def test_say_tts():
    need_say()
    from rvt.engines.tts import SayTTS

    chunks = list(SayTTS().synthesize("Hola, buenos días.", "es"))
    assert chunks and chunks[0].sample_rate == 22050
    assert sum(len(c.pcm) for c in chunks) > 22050  # over half a second


def test_mlx_whisper(english_speech):
    need("mlx_whisper")
    from rvt.engines.stt import MlxWhisperSTT

    out = MlxWhisperSTT("small").transcribe(english_speech, "en")
    assert "hello" in out.text.lower()


def test_faster_whisper(english_speech):
    need("faster_whisper")
    from rvt.engines.stt import FasterWhisperSTT

    out = FasterWhisperSTT("small").transcribe(english_speech, "en")
    assert "hello" in out.text.lower()


def test_nllb():
    need("ctranslate2", "sentencepiece", "huggingface_hub")
    from rvt.engines.base import MTRequest
    from rvt.engines.mt import NllbTranslator

    (out,) = NllbTranslator().translate(
        [MTRequest("Hello, how are you today?", "en", "es")]
    )
    assert any(w in out.lower() for w in SPANISH_WORDS), out


def test_nllb_keeps_placeholders():
    need("ctranslate2", "sentencepiece", "huggingface_hub")
    from rvt.engines.base import MTRequest
    from rvt.engines.mt import NllbTranslator

    (out,) = NllbTranslator().translate(
        [MTRequest("Please send the [T0] today.", "en", "es")]
    )
    assert "[T0]" in out.replace(" ", "").replace("[t0]", "[T0]")


def test_piper():
    need("piper", "huggingface_hub")
    from rvt.engines.tts import PiperTTS

    chunks = list(PiperTTS().synthesize("Hola, buenos días.", "es"))
    assert chunks and chunks[0].sample_rate == 22050
    assert sum(len(c.pcm) for c in chunks) > 0


def test_silero_vad(english_speech):
    need("onnxruntime")
    from rvt.engines.vad import SileroVAD, download_silero

    vad = SileroVAD(download_silero(MODELS_DIR))
    pcm = float_to_pcm16(english_speech)
    step = vad.frame_samples * 2
    probs = [
        vad.speech_prob(pcm[i : i + step]) for i in range(0, len(pcm) - step, step)
    ]
    assert max(probs) > 0.8
    quiet = SileroVAD(download_silero(MODELS_DIR))
    silence = b"\0\0" * vad.frame_samples
    assert max(quiet.speech_prob(silence) for _ in range(10)) < 0.2


def test_full_loop_through_the_server(english_speech):
    need("ctranslate2", "sentencepiece", "huggingface_hub")
    from fastapi.testclient import TestClient

    from rvt.engines.base import Engines
    from rvt.engines.mt import NllbTranslator
    from rvt.engines.tts import AutoTTS
    from rvt.engines.vad import WebRtcVAD
    from rvt.server import create_app

    engines = Engines(
        new_vad=WebRtcVAD, stt=make_stt(), mt=NllbTranslator(), tts=AutoTTS()
    )
    app = create_app(
        make_settings(vad_engine="webrtc", hangover_ms=500, min_speech_ms=200),
        engines=engines,
        llm=FakeLLM(LLMResult(text="")),
        warmup=True,
    )
    lead = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)
    tail = np.zeros(SAMPLE_RATE, dtype=np.float32)
    pcm = float_to_pcm16(np.concatenate([lead, english_speech, tail]))
    with TestClient(app) as client:
        wait_ready(client, timeout=600)
        with client.websocket_connect("/v1/stream") as ws:
            start(ws, source_lang="en", target_lang="es")
            for i in range(0, len(pcm), 640):
                ws.send_bytes(pcm[i : i + 640])
            got = recv_until(ws, "turn_metrics")
    by_type = {m["type"]: m for m in got if isinstance(m, dict)}
    assert "hello" in by_type["transcript"]["text"].lower()
    translation = by_type["translation"]["text"].lower()
    assert any(w in translation for w in SPANISH_WORDS), translation
    audio = b"".join(m for m in got if isinstance(m, bytes))
    assert len(pcm16_to_float(audio)) > by_type["audio_start"]["sample_rate"] // 4
    timings = by_type["turn_metrics"]["timings_ms"]
    print(json.dumps(timings))
    assert timings["eos_to_first_audio"] > 0
    assert get_language("es").code == by_type["translation"]["target_lang"]
