"""LLM-as-judge: one 0-100 score per translation (meaning and fluency
together), in batches of 20 per call, cached on disk so reruns don't call
again. Through ``claude -p`` by default (``make_provider``)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from ..languages import get_language
from ..llm import LLMError, LLMProvider
from ..retry import retry_async

_LOG = logging.getLogger(__name__)
DEFAULT_CACHE = Path("data/eval/judge-cache.jsonl")
BATCH_SIZE = 20
CONCURRENCY = 3

SYSTEM = """You are a strict, experienced translation quality judge.
For each item you get the SOURCE sentence, a professional REFERENCE \
translation and a HYPOTHESIS (a machine translation, possibly of a \
speech-recognised version of the source). Score the HYPOTHESIS from 0 to 100 \
for how well it conveys the meaning of the SOURCE (adequacy) and how natural \
and grammatical it is in the target language (fluency), combined.

Rubric:
- 100: the full meaning, nothing added or lost, and natural, fluent target text.
- 80-99: the meaning is fully kept; minor wording, style or grammar slips.
- 60-79: mostly right; one detail lost, wrong or garbled (a name, number or \
term), or noticeably awkward.
- 40-59: the gist survives, but important parts are wrong or missing.
- 20-39: only fragments of the meaning are right.
- 1-19: barely related to the source.
- 0: unrelated, empty, or in the wrong language.

The reference is a guide, not the only correct answer: a different wording \
with the same meaning deserves a high score. Judge each item on its own."""

SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "score": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["id", "score"],
            },
        }
    },
    "required": ["scores"],
}


@dataclass(frozen=True)
class JudgeItem:
    id: str
    source: str
    reference: str
    hypothesis: str


def item_key(model: str, source_lang: str, target_lang: str, item: JudgeItem) -> str:
    raw = json.dumps(
        [model, source_lang, target_lang, item.source, item.hypothesis],
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


class JudgeCache:
    """Append-only JSON lines: ``{"key": ..., "score": ...}``."""

    def __init__(self, path: Path = DEFAULT_CACHE) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.scores: dict[str, int] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self.scores[row["key"]] = int(row["score"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue

    def get(self, key: str) -> int | None:
        return self.scores.get(key)

    def put(self, entries: dict[str, int]) -> None:
        with self._lock:
            self.scores.update(entries)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                for key, score in entries.items():
                    f.write(json.dumps({"key": key, "score": score}) + "\n")


class BadJudgement(LLMError):
    pass


class OverBudget(LLMError):
    """Not retried: the call budget is spent."""


class _Transient(LLMError):
    pass


def build_prompt(items: list[JudgeItem], source_lang: str, target_lang: str) -> str:
    src, tgt = get_language(source_lang).name, get_language(target_lang).name
    payload = [
        {
            "id": it.id,
            "source": it.source,
            "reference": it.reference,
            "hypothesis": it.hypothesis,
        }
        for it in items
    ]
    return (
        f"Score each {src} → {tgt} translation. Return a JSON object whose "
        "`scores` array has one `{id, score}` per item, every id exactly once.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=1)
    )


def parse_scores(structured: object, ids: list[str]) -> dict[str, int]:
    rows = (structured or {}).get("scores") if isinstance(structured, dict) else None
    if not isinstance(rows, list):
        raise BadJudgement("judge returned no scores array")
    out: dict[str, int] = {}
    for row in rows:
        try:
            sid, score = str(row["id"]), int(row["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if sid in ids and 0 <= score <= 100:
            out[sid] = score
    missing = [i for i in ids if i not in out]
    if missing:
        raise BadJudgement(f"judge skipped {len(missing)} of {len(ids)} items")
    return out


class Judge:
    def __init__(
        self,
        provider: LLMProvider,
        cache: JudgeCache,
        *,
        batch_size: int = BATCH_SIZE,
        concurrency: int = CONCURRENCY,
        attempts: int = 4,
        backoff_base: float = 2.0,
        max_calls: int | None = None,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.batch_size = batch_size
        self.attempts = attempts
        self.backoff_base = backoff_base
        # Shared by every score() call, so concurrent pairs stay within it.
        self._slots = asyncio.Semaphore(concurrency)
        self.max_calls = max_calls  # a hard budget on LLM calls
        self.calls = 0
        self.cache_hits = 0
        self.failed_batches = 0
        self.cost_usd = 0.0

    async def _batch(
        self, items: list[JudgeItem], source_lang: str, target_lang: str
    ) -> dict[str, int]:
        # Short local ids inside a batch; mapped back below.
        local = [
            JudgeItem(str(i + 1), it.source, it.reference, it.hypothesis)
            for i, it in enumerate(items)
        ]
        ids = [it.id for it in local]
        prompt = build_prompt(local, source_lang, target_lang)

        async def call() -> dict[str, int]:
            async with self._slots:
                if self.max_calls is not None and self.calls >= self.max_calls:
                    raise OverBudget(f"judge call budget ({self.max_calls}) used up")
                self.calls += 1
                try:
                    result = await self.provider.complete(
                        prompt, system=SYSTEM, json_schema=SCHEMA
                    )
                except LLMError as exc:  # timeouts, CLI errors: retried
                    raise _Transient(str(exc)) from exc
            self.cost_usd += result.cost_usd
            return parse_scores(result.structured, ids)

        scores = await retry_async(
            call,
            attempts=self.attempts,
            base=self.backoff_base,
            cap=60.0,
            retry_on=(BadJudgement, _Transient),
            what="judge batch",
        )
        return {items[int(k) - 1].id: v for k, v in scores.items()}

    async def score(
        self,
        items: list[JudgeItem],
        source_lang: str,
        target_lang: str,
        *,
        cache_only: bool = False,
    ) -> dict[str, int | None]:
        """Score per item id; None where the judge failed after retries (or,
        with ``cache_only``, where nothing was cached). An empty hypothesis
        scores 0 without a call (rubric: empty → 0)."""
        model = self.provider.model
        out: dict[str, int | None] = {}
        todo: dict[str, JudgeItem] = {}  # cache key → one item to send
        keys: dict[str, str] = {}
        for it in items:
            if not it.hypothesis.strip():
                out[it.id] = 0
                continue
            key = item_key(model, source_lang, target_lang, it)
            keys[it.id] = key
            cached = self.cache.get(key)
            if cached is not None:
                out[it.id] = cached
                self.cache_hits += 1
            elif not cache_only:
                todo.setdefault(key, it)
        pending = list(todo.items())
        batches = [
            pending[i : i + self.batch_size]
            for i in range(0, len(pending), self.batch_size)
        ]

        async def run(batch: list[tuple[str, JudgeItem]]) -> None:
            try:
                scores = await self._batch(
                    [it for _, it in batch], source_lang, target_lang
                )
            except LLMError as exc:
                self.failed_batches += 1
                _LOG.warning("judge batch failed", extra={"error": str(exc)[:200]})
                return
            self.cache.put({key: scores[it.id] for key, it in batch})

        await asyncio.gather(*(run(b) for b in batches))
        for it in items:
            if it.id not in out:
                out[it.id] = self.cache.get(keys[it.id])
        return out
