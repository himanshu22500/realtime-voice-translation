"""Build the configured engines from settings."""

from __future__ import annotations

from functools import partial

from ..config import Settings
from ..llm import LLMProvider, make_provider
from .base import Engines
from .stub import EnergyVAD, StubMT, StubSTT, StubTTS


def make_vad_factory(settings: Settings):
    kind = settings.vad_engine
    if kind == "silero":
        from .vad import SileroVAD, download_silero

        path = download_silero(settings.models_dir)
        return partial(SileroVAD, path)
    if kind == "webrtc":
        from .vad import WebRtcVAD

        return partial(WebRtcVAD, settings.webrtc_aggressiveness)
    if kind == "energy":
        return EnergyVAD
    raise ValueError(f"unknown RVT_VAD_ENGINE {kind!r}")


def make_stt(settings: Settings):
    primary = _make_one_stt(settings)
    if settings.stt_spillover == "faster-whisper":
        from .stt import FasterWhisperSTT, SpilloverSTT

        overflow = FasterWhisperSTT(
            settings.stt_model, threads=settings.stt_spillover_threads
        )
        return SpilloverSTT(primary, overflow)
    return primary


def _make_one_stt(settings: Settings):
    kind = settings.stt_engine
    if kind == "mlx":
        from .stt import MlxWhisperSTT

        return MlxWhisperSTT(settings.stt_model)
    if kind == "faster-whisper":
        from .stt import FasterWhisperSTT

        return FasterWhisperSTT(settings.stt_model)
    if kind == "stub":
        return StubSTT()
    raise ValueError(f"unknown RVT_STT_ENGINE {kind!r}")


def make_mt(settings: Settings, llm: LLMProvider | None = None):
    kind = settings.mt_engine
    if kind == "nllb":
        from .mt import NllbTranslator

        return NllbTranslator(settings.mt_model, beam_size=settings.mt_beam_size)
    if kind == "llm":
        from .mt import LLMTranslator

        return LLMTranslator(llm or make_llm(settings))
    if kind == "stub":
        return StubMT()
    raise ValueError(f"unknown RVT_MT_ENGINE {kind!r}")


def make_tts(settings: Settings):
    kind = settings.tts_engine
    if kind == "piper":
        from .tts import PiperTTS

        return PiperTTS()
    if kind == "say":
        from .tts import SayTTS

        return SayTTS()
    if kind == "auto":
        from .tts import AutoTTS

        return AutoTTS()
    if kind == "stub":
        return StubTTS()
    raise ValueError(f"unknown RVT_TTS_ENGINE {kind!r}")


def make_llm(settings: Settings) -> LLMProvider:
    return make_provider(
        settings.llm_model,
        claude_bin=settings.claude_bin,
        timeout=settings.llm_timeout_s,
    )


def build_engines(settings: Settings, llm: LLMProvider | None = None) -> Engines:
    return Engines(
        new_vad=make_vad_factory(settings),
        stt=make_stt(settings),
        mt=make_mt(settings, llm),
        tts=make_tts(settings),
    )
