"""Load test: N concurrent synthetic sessions replay real speech into the
server in real time and measure what a listener would experience.

- Every session streams 20 ms frames at real-time pace (like a microphone),
  plays ``turns`` utterances picked with a seeded RNG, and keeps streaming
  silence between them, so endpointing works exactly as in production.
- Latency is measured on the client: last speech frame sent → first
  translated audio byte received (``client.py``).
- Each server turn also reports its stage timings, split into queue wait and
  compute. Averaged per concurrency level, that split shows which stage
  saturates first: the profile.
- Sessions start spread over ``ramp_s`` (seeded), so they don't all speak
  in lockstep.

Test audio comes from ``rvt loadtest-audio``: the author-written sentences in
``data/loadtest_en.txt`` rendered with macOS ``say`` (a different TTS from
the server's Piper voices).
"""

from __future__ import annotations

import asyncio
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .audio import SAMPLE_RATE, read_wav, resample, write_wav
from .client import SessionResult, run_session

STAGES = ("stt", "mt", "tts")


def sentences(name: str = "loadtest_en.txt") -> list[str]:
    text = (resources.files("rvt") / "data" / name).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def generate_audio(out_dir: Path, language: str = "en") -> list[Path]:
    """Render the load-test sentences with ``say`` to 16 kHz WAV (cached),
    with 300 ms of leading silence like a real pickup."""
    from .engines.tts import SayTTS

    tts = SayTTS()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, sentence in enumerate(sentences()):
        path = out_dir / f"{i:03d}.wav"
        if not path.exists():
            audio, rate = tts.render(sentence, language, sample_rate=SAMPLE_RATE)
            audio = resample(audio, rate, SAMPLE_RATE)
            lead = np.zeros(int(0.3 * SAMPLE_RATE), dtype=np.float32)
            write_wav(path, np.concatenate([lead, audio]), SAMPLE_RATE)
        paths.append(path)
    (out_dir / "sentences.txt").write_text("\n".join(sentences()) + "\n")
    return paths


def load_audio(audio_dir: Path) -> list[np.ndarray]:
    clips = []
    for path in sorted(audio_dir.glob("*.wav")):
        audio, rate = read_wav(path)
        clips.append(resample(audio, rate, SAMPLE_RATE))
    if not clips:
        raise FileNotFoundError(f"no .wav files in {audio_dir}; run rvt loadtest-audio")
    return clips


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _round(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


@dataclass
class LevelResult:
    sessions: int
    turns_expected: int
    results: list[SessionResult]
    wall_s: float
    metrics_before: str
    metrics_after: str

    def summary(self) -> dict[str, Any]:
        utterances = [u for r in self.results for u in r.utterances]
        latencies = [u.latency_s * 1000 for u in utterances if u.latency_s is not None]
        completed = [u for u in utterances if u.latency_s is not None and u.completed]
        stage: dict[str, dict[str, float | None]] = {}
        for name in (*STAGES, "endpoint_delay", "eos_to_first_audio"):
            keys = (
                [name]
                if name in ("endpoint_delay", "eos_to_first_audio")
                else [f"{name}_queue", name if name != "tts" else "tts_first"]
            )
            for key in keys:
                vals = [
                    t[key] for u in utterances for t in u.server_timings if key in t
                ]
                stage[key] = {
                    "mean_ms": _round(statistics.fmean(vals)) if vals else None,
                    "p95_ms": _round(percentile(vals, 95)),
                }
        dropped: dict[str, int] = {}
        for u in utterances:
            for reason in u.dropped:
                dropped[reason] = dropped.get(reason, 0) + 1
        return {
            "sessions": self.sessions,
            "turns_expected": self.turns_expected,
            "turns_completed": len(completed),
            "completion_rate": round(len(completed) / self.turns_expected, 4)
            if self.turns_expected
            else None,
            "latency_ms": {
                "p50": _round(percentile(latencies, 50)),
                "p90": _round(percentile(latencies, 90)),
                "p95": _round(percentile(latencies, 95)),
                "p99": _round(percentile(latencies, 99)),
                "mean": _round(statistics.fmean(latencies)) if latencies else None,
                "max": _round(max(latencies)) if latencies else None,
                "n": len(latencies),
            },
            "server_stages": stage,
            "dropped": dropped,
            "session_errors": [r.error for r in self.results if r.error],
            "wall_s": round(self.wall_s, 1),
            "mt_batch_size_mean": _histogram_mean(
                self.metrics_before, self.metrics_after, "rvt_mt_batch_size"
            ),
            "stt_turns_by_engine": _counter_delta(
                self.metrics_before, self.metrics_after, "rvt_stt_turns_total"
            ),
            "event_loop_lag_p_over_50ms": _histogram_share_over(
                self.metrics_before,
                self.metrics_after,
                "rvt_event_loop_lag_seconds",
                0.05,
            ),
        }


def _histogram(text: str, name: str) -> tuple[dict[float, float], float, float]:
    buckets: dict[float, float] = {}
    total = count = 0.0
    for line in text.splitlines():
        if line.startswith(f"{name}_bucket"):
            le = line.split('le="')[1].split('"')[0]
            buckets[float("inf") if le == "+Inf" else float(le)] = float(
                line.split()[-1]
            )
        elif line.startswith(f"{name}_sum"):
            total = float(line.split()[-1])
        elif line.startswith(f"{name}_count"):
            count = float(line.split()[-1])
    return buckets, total, count


def _counter_delta(before: str, after: str, name: str) -> dict[str, int]:
    """Per-label increase of a counter with one label over the run."""

    def read(text: str) -> dict[str, float]:
        out = {}
        for line in text.splitlines():
            if line.startswith(f"{name}{{"):
                label = line.split('="', 1)[1].split('"', 1)[0]
                out[label] = float(line.split()[-1])
        return out

    b0, b1 = read(before), read(after)
    return {k: int(v - b0.get(k, 0.0)) for k, v in b1.items() if v > b0.get(k, 0.0)}


def _histogram_mean(before: str, after: str, name: str) -> float | None:
    _, s0, c0 = _histogram(before, name)
    _, s1, c1 = _histogram(after, name)
    return round((s1 - s0) / (c1 - c0), 2) if c1 > c0 else None


def _histogram_share_over(
    before: str, after: str, name: str, threshold: float
) -> float | None:
    """Share of observations above ``threshold`` (a bucket bound) in the run."""
    b0, _, c0 = _histogram(before, name)
    b1, _, c1 = _histogram(after, name)
    if c1 <= c0:
        return None
    under = b1.get(threshold, 0.0) - b0.get(threshold, 0.0)
    return round(1 - under / (c1 - c0), 4)


async def _scrape(metrics_url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            return (await client.get(metrics_url)).text
    except httpx.HTTPError:
        return ""


def _session_kwargs(seed: int, index: int, common: dict[str, Any]) -> dict[str, Any]:
    return common | {"gap_s": rng_gap(seed, index), "keep_audio": False}


async def _run_sessions(
    url: str,
    clips: list[np.ndarray],
    indices: list[int],
    plans: list[list[int]],
    starts: list[float],
    seed: int,
    common: dict[str, Any],
) -> list[SessionResult]:
    async def one(index: int) -> SessionResult:
        await asyncio.sleep(starts[index])
        return await run_session(
            url,
            [clips[i] for i in plans[index]],
            **_session_kwargs(seed, index, common),
        )

    return list(await asyncio.gather(*(one(i) for i in indices)))


def _worker(args: tuple) -> list[SessionResult]:
    """One load-generator process: its own event loop for a share of the
    sessions, so the generator isn't the bottleneck it's measuring."""
    return asyncio.run(_run_sessions(*args))


async def run_level(
    url: str,
    clips: list[np.ndarray],
    *,
    sessions: int,
    turns: int,
    seed: int,
    ramp_s: float,
    source_lang: str,
    target_lang: str,
    api_key: str = "",
    turn_timeout_s: float = 30.0,
    workers: int = 1,
) -> LevelResult:
    """``workers`` > 1 spreads the sessions over that many processes."""
    rng = random.Random(seed * 1000 + sessions)
    plans = [[rng.randrange(len(clips)) for _ in range(turns)] for _ in range(sessions)]
    starts = [rng.uniform(0, ramp_s) for _ in range(sessions)]
    metrics_url = url.replace("ws://", "http://").replace("wss://", "https://")
    metrics_url = metrics_url.rsplit("/v1/", 1)[0] + "/metrics"
    common = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "api_key": api_key,
        "turn_timeout_s": turn_timeout_s,
    }
    before = await _scrape(metrics_url)
    began = time.perf_counter()
    workers = max(1, min(workers, sessions))
    if workers == 1:
        results = await _run_sessions(
            url, clips, list(range(sessions)), plans, starts, seed, common
        )
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        groups = [list(range(w, sessions, workers)) for w in range(workers)]
        ctx = mp.get_context("spawn")
        loop = asyncio.get_running_loop()
        with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
            parts = await asyncio.gather(
                *(
                    loop.run_in_executor(
                        pool,
                        _worker,
                        (url, clips, group, plans, starts, seed, common),
                    )
                    for group in groups
                )
            )
        by_index = {
            i: r
            for group, part in zip(groups, parts, strict=True)
            for i, r in zip(group, part, strict=True)
        }
        results = [by_index[i] for i in range(sessions)]
    wall = time.perf_counter() - began
    after = await _scrape(metrics_url)
    return LevelResult(sessions, sessions * turns, results, wall, before, after)


def rng_gap(seed: int, index: int) -> float:
    """Pause between a session's turns: 0.5-1.5 s, seeded per session."""
    return random.Random(seed * 7919 + index).uniform(0.5, 1.5)
