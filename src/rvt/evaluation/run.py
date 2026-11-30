"""The FLORES-200 accuracy eval.

For each language pair, on the same sentence ids:

1. **Text only.** The source text through the MT engine in-process, split
   into sentences exactly as the server splits a transcript.
2. **Speech loop.** The source spoken by macOS ``say`` (clean, or through the
   simulated phone channel) and streamed into a running server like a
   microphone (``rvt.client.run_session``, several sessions at once). The
   server's transcript and translation are what get scored.

Scores: corpus chrF++ and BLEU against the FLORES reference, ASR WER of the
transcript against the source text, an LLM judge (0-100), and the turn
completion rate. The gap between (1) and (2) is what speech costs.

Everything is cached under ``runs/eval/<name>/`` (one JSON line per sentence),
so an interrupted run resumes where it stopped."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import SAMPLE_RATE, read_wav
from ..client import run_session
from ..engines.base import MTRequest, Translator
from ..languages import get_language
from ..results import RESULTS_DIR, run_metadata, write_result
from ..text import split_sentences
from . import audio_gen, flores
from .judge import Judge, JudgeItem
from .metrics import corpus_scores, sentence_chrf, wer

_LOG = logging.getLogger(__name__)
LEAD_SILENCE_S = 0.3  # before each utterance, so the VAD's pre-roll has room
MT_BATCH = 16


def parse_scale(text: str) -> dict[str, int]:
    """``en-es:clean=100,en-es:phone=50`` → ``{"en-es:clean": 100, ...}``."""
    out = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        key, sep, value = item.partition("=")
        pair, colon, condition = key.strip().partition(":")
        if not sep or not colon:
            raise ValueError(f"bad scale {item!r}: use pair:condition=n")
        parse_pairs(pair)
        out[f"{pair}:{condition}"] = int(value)
    return out


def parse_pairs(text: str) -> list[tuple[str, str]]:
    pairs = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        src, sep, tgt = item.partition("-")
        if not sep:
            raise ValueError(f"bad pair {item!r}: use src-tgt, e.g. en-es")
        get_language(src), get_language(tgt)
        pairs.append((src, tgt))
    return pairs


def pair_name(pair: tuple[str, str]) -> str:
    return f"{pair[0]}-{pair[1]}"


@dataclass
class FloresConfig:
    pairs: list[tuple[str, str]]
    name: str
    n: int = 150
    seed: int = 0
    conditions: list[str] = field(default_factory=lambda: ["clean"])
    # Pairs that also run the non-clean conditions; None: every pair.
    phone_pairs: list[tuple[str, str]] | None = None
    url: str = "ws://127.0.0.1:8790/v1/stream"
    sessions: int = 4
    speed: float = 3.0
    turn_timeout_s: float = 60.0
    # Silence after each utterance's turns complete (audio time), and how long
    # to wait for the VAD to report speech: generous, so a server that lags
    # behind can't shift a late turn onto the next sentence.
    gap_s: float = 1.5
    start_timeout_s: float = 30.0
    round_size: int = 40  # sentences per checkpoint to disk
    judge: bool = True
    judge_text: bool = True
    flores_dir: Path = flores.DEFAULT_DIR
    audio_dir: Path = audio_gen.DEFAULT_DIR
    runs_dir: Path = Path("runs/eval")
    results_dir: Path = RESULTS_DIR
    # How the server under test was started (recorded in the result).
    server_note: str = ""
    # Per pair and condition ("en-es:phone"): sentences to run, overriding
    # ``n`` (always the first ones of the same seeded order, so nested).
    scale: dict[str, int] = field(default_factory=dict)
    # Per pair and condition: how many of those sentences to judge (first of
    # the seeded order). Empty: judge every one. Missing key: judge none.
    judge_n: dict[str, int] = field(default_factory=dict)
    # Judge the text-only output only from the cache (no new LLM calls).
    judge_text_cached_only: bool = False

    def n_for(self, pair: tuple[str, str], condition: str) -> int:
        return self.scale.get(f"{pair_name(pair)}:{condition}", self.n)

    def judged_for(self, pair: tuple[str, str], condition: str) -> int | None:
        """How many to judge; None: all of them."""
        if not self.judge_n:
            return None
        return self.judge_n.get(f"{pair_name(pair)}:{condition}", 0)

    def conditions_for(self, pair: tuple[str, str]) -> list[str]:
        out = []
        for cond in self.conditions:
            if cond == "clean" or self.phone_pairs is None or pair in self.phone_pairs:
                out.append(cond)
        return out


# --- per-sentence files ------------------------------------------------------- #


def read_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[int(row["id"])] = row
    return rows


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- text-only MT ------------------------------------------------------------- #


def translate_texts(
    translator: Translator, texts: list[str], src: str, tgt: str
) -> list[str]:
    """Each text split into sentences like the server does, translated in
    batches, joined back."""
    owners: list[int] = []
    requests: list[MTRequest] = []
    for i, text in enumerate(texts):
        for sentence in split_sentences(text) or [text]:
            owners.append(i)
            requests.append(MTRequest(sentence, src, tgt))
    outputs: list[str] = []
    for start in range(0, len(requests), MT_BATCH):
        outputs += translator.translate(requests[start : start + MT_BATCH])
    joined: list[list[str]] = [[] for _ in texts]
    for owner, out in zip(owners, outputs, strict=True):
        joined[owner].append(out.strip())
    return [" ".join(parts) for parts in joined]


def text_baseline(
    cfg: FloresConfig,
    data: dict[tuple[str, str], dict[str, dict[int, str]]],
    make_translator: Callable[[], Translator],
) -> dict[tuple[str, str], dict[int, dict[str, Any]]]:
    """Text-only translations for every pair (cached); the model is loaded
    only if something is missing, and dropped afterwards."""
    translator: Translator | None = None
    out = {}
    for pair, texts in data.items():
        path = cfg.runs_dir / cfg.name / f"{pair_name(pair)}-text.jsonl"
        rows = read_jsonl(path)
        todo = [sid for sid in texts["source"] if sid not in rows]
        if todo:
            if translator is None:
                translator = make_translator()
            started = time.perf_counter()
            hyps = translate_texts(
                translator, [texts["source"][s] for s in todo], *pair
            )
            _LOG.info(
                "text-only MT done",
                extra={
                    "pair": pair_name(pair),
                    "sentences": len(todo),
                    "seconds": round(time.perf_counter() - started, 1),
                },
            )
            new: list[dict[str, Any]] = [
                {
                    "id": sid,
                    "source": texts["source"][sid],
                    "reference": texts["reference"][sid],
                    "translation": hyp,
                    "chrf": sentence_chrf(hyp, texts["reference"][sid]),
                }
                for sid, hyp in zip(todo, hyps, strict=True)
            ]
            append_jsonl(path, new)
            rows.update({r["id"]: r for r in new})
        out[pair] = {sid: rows[sid] for sid in texts["source"]}
    if translator is not None:
        inner = getattr(translator, "_translator", None)
        if inner is not None and hasattr(inner, "unload_model"):
            inner.unload_model()
        del translator
        gc.collect()
    return out


# --- the speech loop ---------------------------------------------------------- #


def load_utterance(path: Path) -> np.ndarray:
    audio, rate = read_wav(path)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {rate}")
    lead = np.zeros(int(LEAD_SILENCE_S * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([lead, audio])


async def speech_loop(
    cfg: FloresConfig,
    pair: tuple[str, str],
    condition: str,
    texts: dict[str, dict[int, str]],
    audio_paths: dict[int, Path],
) -> dict[int, dict[str, Any]]:
    src, tgt = pair
    path = cfg.runs_dir / cfg.name / f"{pair_name(pair)}-{condition}.jsonl"
    rows = read_jsonl(path)
    todo = [sid for sid in sorted(texts["source"]) if sid not in rows]
    for start in range(0, len(todo), cfg.round_size):
        chunk = todo[start : start + cfg.round_size]
        slices = [chunk[k :: cfg.sessions] for k in range(cfg.sessions)]
        slices = [s for s in slices if s]
        started = time.perf_counter()
        results = await asyncio.gather(
            *(
                run_session(
                    cfg.url,
                    [load_utterance(audio_paths[sid]) for sid in ids],
                    source_lang=src,
                    target_lang=tgt,
                    references=[texts["reference"][sid] for sid in ids],
                    speed=cfg.speed,
                    turn_timeout_s=cfg.turn_timeout_s,
                    gap_s=cfg.gap_s,
                    start_timeout_s=cfg.start_timeout_s,
                )
                for ids in slices
            )
        )
        new: list[dict[str, Any]] = []
        for ids, session in zip(slices, results, strict=True):
            for index, sid in enumerate(ids):
                utt = (
                    session.utterances[index]
                    if index < len(session.utterances)
                    else None
                )
                translation = utt.translation if utt else ""
                new.append(
                    {
                        "id": sid,
                        "source": texts["source"][sid],
                        "reference": texts["reference"][sid],
                        "transcript": utt.transcript if utt else "",
                        "translation": translation,
                        "completed": bool(utt and utt.completed),
                        "turns": len(utt.turns) if utt else 0,
                        "session_index": index,
                        "dropped": utt.dropped if utt else [],
                        "server_timings": utt.server_timings if utt else [],
                        "session_error": session.error,
                        "chrf": sentence_chrf(translation, texts["reference"][sid]),
                    }
                )
        append_jsonl(path, new)
        rows.update({r["id"]: r for r in new})
        _LOG.info(
            "speech loop progress",
            extra={
                "pair": pair_name(pair),
                "condition": condition,
                "done": len(rows),
                "of": len(texts["source"]),
                "round_s": round(time.perf_counter() - started, 1),
                "errors": sum(1 for s in results if s.error),
            },
        )
    return {sid: rows[sid] for sid in sorted(texts["source"])}


# --- scoring ------------------------------------------------------------------- #


def _judge_items(rows: dict[int, dict[str, Any]]) -> list[JudgeItem]:
    return [
        JudgeItem(str(sid), r["source"], r["reference"], r["translation"])
        for sid, r in sorted(rows.items())
    ]


def _judge_stats(scores: dict[str, int | None] | None) -> dict[str, Any]:
    if scores is None:
        return {}
    got = [s for s in scores.values() if s is not None]
    return {
        "judge_mean": round(statistics.fmean(got), 2) if got else None,
        "judge_median": statistics.median(got) if got else None,
        "judge_n": len(got),
    }


def score_condition(
    pair: tuple[str, str],
    ids: list[int],
    loop_rows: dict[int, dict[str, Any]],
    text_rows: dict[int, dict[str, Any]],
    loop_judge: dict[str, int | None] | None,
    text_judge: dict[str, int | None] | None,
) -> dict[str, Any]:
    """Every sentence counts: a turn that never came back scores as an empty
    translation (and an empty transcript for WER)."""
    tgt = pair[1]
    loop = [loop_rows.get(sid, {}) for sid in ids]
    refs = [text_rows[sid]["reference"] for sid in ids]
    sources = [text_rows[sid]["source"] for sid in ids]
    hyps = [r.get("translation", "") for r in loop]
    speech = corpus_scores(hyps, refs, tgt)
    text = corpus_scores([text_rows[sid]["translation"] for sid in ids], refs, tgt)
    completed = sum(1 for r in loop if r.get("completed"))
    metrics: dict[str, Any] = {
        "n": len(ids),
        "completed": completed,
        "completion_rate": round(completed / len(ids), 4) if ids else None,
        "dropped_turns": sum(len(r.get("dropped", [])) for r in loop),
        "multi_turn": sum(1 for r in loop if r.get("turns", 0) > 1),
        "no_turn": sum(1 for r in loop if r and not r.get("turns")),
        "session_errors": sum(1 for r in loop if r.get("session_error")),
        "chrf": speech.chrf,
        "bleu": speech.bleu,
        "bleu_tokenize": speech.bleu_tokenize,
        "wer": round(wer(sources, [r.get("transcript", "") for r in loop]), 4),
    }
    metrics.update(_judge_stats(loop_judge))
    metrics["text_only_chrf"] = text.chrf
    metrics["text_only_bleu"] = text.bleu
    metrics["text_only_ids"] = "same sentence ids as the speech loop"
    text_stats = _judge_stats(text_judge)
    for key, value in text_stats.items():
        metrics[f"text_only_{key}"] = value
    return metrics


# --- the whole run ------------------------------------------------------------- #


def _default_translator() -> Translator:
    from ..config import Settings
    from ..engines.mt import NllbTranslator

    settings = Settings()
    return NllbTranslator(settings.mt_model, beam_size=settings.mt_beam_size)


def _server_info(url: str) -> dict[str, Any]:
    import httpx

    base = url.replace("ws://", "http://").replace("wss://", "https://")
    base = base.split("/v1/")[0]
    try:
        return httpx.get(f"{base}/readyz", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return {}


async def run_flores(
    cfg: FloresConfig,
    *,
    judge: Judge | None = None,
    make_translator: Callable[[], Translator] = _default_translator,
    render: audio_gen.Renderer | None = None,
    settings: Any = None,
    server_info: Callable[[str], dict[str, Any]] = _server_info,
) -> tuple[Path, dict[str, Any]]:
    started = time.time()
    root = flores.ensure_flores(cfg.flores_dir)
    languages = {lang for pair in cfg.pairs for lang in pair}
    corpus = {
        lang: flores.load_split(root, get_language(lang).nllb) for lang in languages
    }
    total = len(next(iter(corpus.values())))
    plan = {
        (pair, cond): flores.select_ids(total, cfg.n_for(pair, cond), cfg.seed)
        for pair in cfg.pairs
        for cond in cfg.conditions_for(pair)
    }
    ids = sorted({sid for chosen in plan.values() for sid in chosen})
    data = {
        pair: {
            "source": {sid: corpus[pair[0]][sid] for sid in ids},
            "reference": {sid: corpus[pair[1]][sid] for sid in ids},
        }
        for pair in cfg.pairs
    }

    # 1. Text only, in-process, before the speech loop (one copy of the model).
    text_rows = text_baseline(cfg, data, make_translator)

    judge_tasks: dict[tuple[tuple[str, str], str], asyncio.Task] = {}
    judged_ids: dict[tuple[tuple[str, str], str], list[int]] = {}

    def start_judging(pair, condition, rows) -> None:
        if judge is None or not cfg.judge:
            return
        k = cfg.judged_for(pair, condition)
        chosen = (
            plan[(pair, condition)]
            if k is None
            else (flores.select_ids(total, k, cfg.seed) if k else [])
        )
        chosen = [sid for sid in chosen if sid in rows]
        if not chosen:
            return
        judged_ids[(pair, condition)] = chosen
        judge_tasks[(pair, condition)] = asyncio.create_task(
            judge.score(_judge_items({s: rows[s] for s in chosen}), *pair)
        )
        if cfg.judge_text:  # the text-only output, on the same sentences
            judge_tasks[(pair, f"text:{condition}")] = asyncio.create_task(
                judge.score(
                    _judge_items({s: text_rows[pair][s] for s in chosen}),
                    *pair,
                    cache_only=cfg.judge_text_cached_only,
                )
            )

    # 2. The speech loop, pair by pair; each pair's judging overlaps the next.
    loop_rows: dict[tuple[tuple[str, str], str], dict[int, dict[str, Any]]] = {}
    for pair in cfg.pairs:
        for condition in cfg.conditions_for(pair):
            chosen = plan[(pair, condition)]
            texts = {
                key: {sid: data[pair][key][sid] for sid in chosen}
                for key in ("source", "reference")
            }
            kwargs: dict[str, Any] = {"render": render} if render is not None else {}
            paths = await asyncio.to_thread(
                audio_gen.ensure_audio,
                texts["source"],
                pair[0],
                condition,
                directory=cfg.audio_dir,
                **kwargs,
            )
            rows = await speech_loop(cfg, pair, condition, texts, paths)
            loop_rows[(pair, condition)] = rows
            start_judging(pair, condition, rows)

    judged = {key: await task for key, task in judge_tasks.items()}

    metrics: dict[str, dict[str, Any]] = {}
    scale: dict[str, dict[str, Any]] = {}
    for (pair, condition), rows in loop_rows.items():
        chosen = plan[(pair, condition)]
        scores = judged.get((pair, condition))
        path = cfg.runs_dir / cfg.name / f"{pair_name(pair)}-{condition}.jsonl"
        if scores is not None:  # per-sentence judge scores next to the outputs
            stored = read_jsonl(path)
            for sid, score in scores.items():
                stored[int(sid)]["judge"] = score
            path.write_text(
                "".join(
                    json.dumps(stored[sid], ensure_ascii=False) + "\n"
                    for sid in sorted(stored)
                ),
                encoding="utf-8",
            )
        m = score_condition(
            pair,
            chosen,
            rows,
            text_rows[pair],
            scores,
            judged.get((pair, f"text:{condition}")),
        )
        if scores is not None:
            m["judged_ids"] = "first judge_n of the seeded order (meta.scale)"
        clean = loop_rows.get((pair, "clean"))
        if condition != "clean" and clean and all(s in clean for s in chosen):
            # The clean run on exactly these sentences: the channel's cost.
            same = score_condition(pair, chosen, clean, text_rows[pair], None, None)
            m["clean_same_ids"] = {
                k: same[k] for k in ("n", "completion_rate", "chrf", "bleu", "wer")
            }
        metrics.setdefault(pair_name(pair), {})[condition] = m
        scale.setdefault(pair_name(pair), {})[condition] = {
            "n": len(chosen),
            "judged": len(judged_ids.get((pair, condition), [])),
        }

    voices = {lang: get_language(lang).say_voice for lang in languages}
    meta = run_metadata(
        settings,
        dataset=flores.FLORES_DATASET,
        seed=cfg.seed,
        scale=scale,
        sentence_ids=ids,
        server=server_info(cfg.url),
        test_audio={
            "tts": "macOS say",
            "voices": voices,
            "sample_rate": SAMPLE_RATE,
            "phone_channel": "8 kHz, 300-3400 Hz, mu-law, -45 dB noise",
        },
        judge=(
            {
                "model": judge.provider.model,
                "calls": judge.calls,
                "cache_hits": judge.cache_hits,
                "failed_batches": judge.failed_batches,
                "cost_usd": round(judge.cost_usd, 4),
            }
            if judge is not None and cfg.judge
            else None
        ),
        wall_clock_s=round(time.time() - started, 1),
    )
    params = {
        "pairs": [pair_name(p) for p in cfg.pairs],
        "n": cfg.n,
        "scale": cfg.scale,
        "judge_n": cfg.judge_n,
        "judge_text_cached_only": cfg.judge_text_cached_only,
        "conditions": cfg.conditions,
        "phone_pairs": (
            None if cfg.phone_pairs is None else [pair_name(p) for p in cfg.phone_pairs]
        ),
        "sessions": cfg.sessions,
        "speed": cfg.speed,
        "turn_timeout_s": cfg.turn_timeout_s,
        "start_timeout_s": cfg.start_timeout_s,
        "gap_s": cfg.gap_s,
        "server_note": cfg.server_note,
        "metrics": {
            "chrf": "corpus chrF++ (sacrebleu, word_order=2)",
            "bleu": "corpus BLEU (sacrebleu; tokenizer per pair in bleu_tokenize)",
            "wer": "ASR word error rate of the transcript vs the source text, "
            "lowercased, punctuation removed",
            "judge": "LLM judge 0-100, adequacy + fluency; empty output = 0",
            "completion_rate": "sentences whose turns all came back",
        },
        "outputs": str(cfg.runs_dir / cfg.name),
        "scale_up": (
            f"rvt eval flores --name {cfg.name} --pairs "
            f"{','.join(pair_name(p) for p in cfg.pairs)} --n 150 "
            f"--seed {cfg.seed} --conditions {','.join(cfg.conditions)}"
            + (
                f" --phone-pairs {','.join(pair_name(p) for p in cfg.phone_pairs)}"
                if cfg.phone_pairs
                else ""
            )
            + " (no --scale / --judge-n: every pair at n=150, everything judged;"
            " sentences and judgements already done are reused from the cache)"
        ),
    }
    payload = {"meta": meta, "params": params, "metrics": metrics}
    path = write_result("eval", payload, name=cfg.name, directory=cfg.results_dir)
    return path, payload
