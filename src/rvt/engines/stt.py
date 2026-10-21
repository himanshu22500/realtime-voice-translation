"""Speech-to-text engines (Whisper).

- ``MlxWhisperSTT``: Whisper on the Apple GPU through MLX. On an M5,
  whisper-small decodes a 3.8 s utterance in ~0.14 s (``rvt bench stt``).
- ``FasterWhisperSTT``: Whisper on CTranslate2, int8 on any CPU; the portable
  fallback (~0.9 s for the same utterance on the same machine).

Whisper weights: MIT (OpenAI). Whisper is not a streaming model: the turn is
decoded once the endpointer says it's over, which is why the turn audio is
short and the decode has to be fast.
"""

from __future__ import annotations

import threading

import numpy as np

from .base import Transcript

# Whisper invents text for silence and noise ("Thank you.", "Subtitles by...").
# Segments that are probably not speech and decoded with low confidence are
# dropped, the way openai-whisper's own no_speech filter works.
NO_SPEECH_PROB = 0.6
LOW_LOGPROB = -1.0

MLX_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


def _keep(segment: dict) -> bool:
    return not (
        segment.get("no_speech_prob", 0.0) > NO_SPEECH_PROB
        and segment.get("avg_logprob", 0.0) < LOW_LOGPROB
    )


class MlxWhisperSTT:
    name = "mlx-whisper"

    def __init__(self, model: str = "small") -> None:
        self.repo = MLX_REPOS.get(model, model)
        # MLX evaluation isn't safe to run from several threads at once.
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        import mlx_whisper

        with self._lock:
            result = mlx_whisper.transcribe(
                audio.astype(np.float32),
                path_or_hf_repo=self.repo,
                language=language,
                condition_on_previous_text=False,
                temperature=(0.0, 0.4),
                verbose=None,
            )
        text = " ".join(
            s["text"].strip() for s in result.get("segments", []) if _keep(s)
        ).strip()
        return Transcript(text=text, language=result.get("language") or language or "")


class FasterWhisperSTT:
    name = "faster-whisper"

    def __init__(
        self, model: str = "small", *, compute_type: str = "int8", threads: int = 4
    ) -> None:
        self.model_name = model
        self.compute_type = compute_type
        self.threads = threads
        self._model = None
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type=self.compute_type,
                    cpu_threads=self.threads,
                )
        segments, info = self._model.transcribe(
            audio.astype(np.float32),
            language=language,
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        kept = [
            s.text.strip()
            for s in segments
            if _keep({"no_speech_prob": s.no_speech_prob, "avg_logprob": s.avg_logprob})
        ]
        return Transcript(text=" ".join(kept).strip(), language=info.language)
