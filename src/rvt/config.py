"""Settings, read from the environment and `.env` (prefix ``RVT_``), validated
at startup: a bad value stops the server with a clear message instead of
failing on the first call."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .languages import LANGUAGES


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RVT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- server ----------------------------------------------------------- #
    host: str = "127.0.0.1"
    port: int = Field(8780, ge=1, le=65535)
    # Default language pair for a new session (ISO 639-1, see languages.py).
    source_lang: str = "en"
    target_lang: str = "es"
    # Comma-separated API keys. Empty: no auth (local use only; logged as a
    # warning). Clients send `Authorization: Bearer <key>`, `X-API-Key`, or
    # `?api_key=` (browsers can't set headers on a WebSocket).
    api_keys: str = ""
    # Comma-separated allowed origins for CORS, or "*". Empty: same-origin only.
    cors_origins: str = ""
    metrics_public: bool = True  # /metrics without an API key (for scrapers)

    # --- limits, backpressure, timeouts -------------------------------------- #
    max_sessions: int = Field(64, ge=1)
    # Turns waiting per session; beyond this new turns are shed (backpressure).
    max_queued_turns: int = Field(3, ge=1)
    turn_timeout_s: float = Field(30.0, gt=0)
    idle_timeout_s: float = Field(60.0, gt=0)  # no message from the client
    max_message_bytes: int = Field(64 * 1024, ge=640)
    shutdown_grace_s: float = Field(10.0, ge=0)

    # --- turn-taking (VAD endpointing) ------------------------------------ #
    vad_engine: Literal["silero", "webrtc", "energy"] = "silero"
    vad_threshold: float = Field(0.5, gt=0, lt=1)
    webrtc_aggressiveness: int = Field(2, ge=0, le=3)
    hangover_ms: int = Field(500, ge=100, le=3000)
    min_speech_ms: int = Field(250, ge=0, le=5000)
    pre_roll_ms: int = Field(200, ge=0, le=2000)
    max_turn_ms: int = Field(15000, ge=1000, le=60000)

    # --- engines ------------------------------------------------------------ #
    stt_engine: Literal["mlx", "faster-whisper", "stub"] = "mlx"
    stt_model: str = "small"
    mt_engine: Literal["nllb", "llm", "stub"] = "nllb"
    mt_model: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
    mt_beam_size: int = Field(1, ge=1, le=8)
    mt_max_batch: int = Field(16, ge=1, le=128)
    # On a glossary miss local MT couldn't fix, ask the LLM to repair the
    # translation. Adds seconds to that turn.
    glossary_llm_repair: bool = False
    tts_engine: Literal["piper", "say", "auto", "stub"] = "auto"

    # Worker threads per stage.
    # VAD threads. 0: VAD runs on the event loop, frame by frame (cheapest
    # with few sessions). N: each audio message's frames go to a pool of N
    # threads (onnxruntime releases the GIL), so the loop stays free.
    vad_workers: int = Field(0, ge=0, le=16)
    stt_workers: int = Field(1, ge=1, le=16)
    # A second STT engine for turns that would queue behind the busy first
    # one (MLX decodes one at a time): faster-whisper on the CPU, same model
    # size. The STT stage then runs at least two workers.
    stt_spillover: Literal["none", "faster-whisper"] = "none"
    stt_spillover_threads: int = Field(4, ge=1, le=16)
    mt_workers: int = Field(1, ge=1, le=16)
    tts_workers: int = Field(2, ge=1, le=16)

    # --- LLM (glossary repair, LLM translation, summaries, eval judge) ------ #
    # `claude-code:<model>`: the local Claude Code CLI (`claude -p`).
    # `anthropic:<model>`: the Messages API, needs ANTHROPIC_API_KEY.
    llm_model: str = "claude-code:claude-opus-5-5"
    claude_bin: str = ""
    llm_timeout_s: float = Field(120.0, gt=0)
    llm_retries: int = Field(2, ge=0, le=5)

    # --- state & observability --------------------------------------------- #
    redis_url: str = ""  # empty: in memory; e.g. redis://localhost:6379/0
    session_ttl_s: int = Field(6 * 3600, ge=60)
    otel_exporter: Literal["none", "console", "otlp"] = "none"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    # --- files --------------------------------------------------------------- #
    models_dir: Path = Path("models")
    data_dir: Path = Path("data")

    @field_validator("source_lang", "target_lang")
    @classmethod
    def _known_language(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in LANGUAGES:
            raise ValueError(
                f"unsupported language {value!r}; use one of {sorted(LANGUAGES)}"
            )
        return value

    @field_validator("llm_model")
    @classmethod
    def _no_fable(cls, value: str) -> str:
        if "fable" in value.lower():
            raise ValueError("Fable models are not used by this project")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Settings:
        if self.min_speech_ms >= self.max_turn_ms:
            raise ValueError("min_speech_ms must be below max_turn_ms")
        return self

    @property
    def api_key_set(self) -> frozenset[str]:
        return frozenset(k.strip() for k in self.api_keys.split(",") if k.strip())

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
