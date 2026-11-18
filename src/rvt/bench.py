"""Stage micro-benchmarks: each engine alone, in-process, no server.

``rvt bench stages`` times STT on the load-test clips, MT at batch sizes
1..N, and TTS time-to-first-chunk, ``repeats`` times each after a warm-up,
and writes the medians and p95s to ``benchmarks/results/stages-*.json``.
The engines and models come from the same settings as the server, so
``RVT_STT_ENGINE=faster-whisper rvt bench stages`` compares engines.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .config import Settings
from .engines.base import MTRequest
from .loadtest import percentile, sentences


def _time(fn: Callable[[], Any], repeats: int) -> dict[str, float | None]:
    fn()  # warm-up
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "p50_ms": round(float(np.median(samples)), 1),
        "p95_ms": _r(percentile(samples, 95)),
        "n": len(samples),
    }


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def bench_stt(settings: Settings, clips: list[np.ndarray], repeats: int) -> dict:
    from .engines.factory import make_stt

    stt = make_stt(settings)
    clip = clips[1 % len(clips)]
    per_clip = []
    stt.transcribe(clip, "en")  # load + warm-up
    for audio in clips:
        start = time.perf_counter()
        stt.transcribe(audio, "en")
        per_clip.append((time.perf_counter() - start) * 1000)
    audio_s = [len(a) / 16000 for a in clips]
    return {
        "engine": stt.name,
        "model": settings.stt_model,
        "one_clip": _time(lambda: stt.transcribe(clip, "en"), repeats)
        | {"audio_s": round(len(clip) / 16000, 2)},
        "all_clips": {
            "p50_ms": _r(percentile(per_clip, 50)),
            "p95_ms": _r(percentile(per_clip, 95)),
            "audio_s_mean": round(float(np.mean(audio_s)), 2),
            "real_time_factor": round(sum(per_clip) / 1000 / sum(audio_s), 4),
            "n": len(per_clip),
        },
    }


def bench_mt(settings: Settings, repeats: int, batch_sizes: list[int]) -> dict:
    from .engines.factory import make_mt

    mt = make_mt(settings)
    lines = sentences()
    out: dict[str, Any] = {"engine": mt.name, "model": settings.mt_model}
    if hasattr(mt, "device"):
        out["device"] = f"{mt.device}/{mt.compute_type}"
        out["beam_size"] = mt.beam_size
    for size in batch_sizes:
        batch = [MTRequest(lines[i % len(lines)], "en", "es") for i in range(size)]

        def run(batch: list[MTRequest] = batch) -> None:
            mt.translate(batch)

        timing = _time(run, repeats)
        timing["ms_per_sentence"] = round((timing["p50_ms"] or 0) / size, 1)
        out[f"batch_{size}"] = timing
    return out


def bench_tts(settings: Settings, repeats: int, language: str = "es") -> dict:
    from .engines.factory import make_tts

    tts = make_tts(settings)
    text = "¿Podría enviarme la factura del mes pasado antes del viernes?"

    def first_chunk() -> None:
        next(iter(tts.synthesize(text, language)))

    return {"engine": tts.name, "language": language} | {
        "first_chunk": _time(first_chunk, repeats)
    }
