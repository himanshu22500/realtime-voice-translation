"""Glossary adherence on an author-written set (``data/glossary_en.jsonl``):
English business, medical and tech sentences, each with one or two terms and
the translation each target language must use.

Text path only, three ways, on the same sentences:

- **no enforcement:** plain MT, then check whether each required term is in
  the output (how often the model picks the house term by itself);
- **placeholders:** ``Pipeline.translate`` with the glossary (placeholders,
  then the inline retry when a placeholder is lost);
- **LLM repair:** the same plus ``glossary_llm_repair`` for what's still
  missing.

A term counts as present if the required translation appears in the output,
ignoring case and accents (``glossary.contains``). This measures adherence
only; whether the term was inflected to fit the sentence is not scored."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import glossary as gl
from ..engines.base import Engines, MTRequest, Translator
from ..llm import LLMProvider
from ..results import RESULTS_DIR, run_metadata, write_result
from .run import translate_texts

DATA = Path(__file__).parent / "data" / "glossary_en.jsonl"


@dataclass(frozen=True)
class GlossaryItem:
    id: str
    domain: str
    text: str
    terms: dict[str, dict[str, str]]  # source term → {lang: required translation}


def load_items(path: Path = DATA) -> list[GlossaryItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            items.append(
                GlossaryItem(row["id"], row["domain"], row["text"], row["terms"])
            )
    return items


def glossary_for(items: list[GlossaryItem], lang: str) -> dict[str, str]:
    """One glossary for the whole set, as a session would have it."""
    out: dict[str, str] = {}
    for item in items:
        for term, translations in item.terms.items():
            if lang in translations:
                out[term] = translations[lang]
    return out


class CountingMT:
    """Wraps a translator and counts calls, to see when the inline retry
    (a second MT call for the same sentence) fired."""

    def __init__(self, inner: Translator) -> None:
        self.inner = inner
        self.name = inner.name
        self.native_glossary = False
        self.calls = 0

    def translate(self, requests: list[MTRequest]) -> list[str]:
        self.calls += 1
        return self.inner.translate(requests)


def _pipeline(mt: CountingMT, llm: LLMProvider | None, repair: bool):
    from opentelemetry import trace

    from ..config import Settings
    from ..engines.stub import EnergyVAD, StubSTT, StubTTS
    from ..pipeline import Pipeline
    from ..telemetry import Metrics

    settings = Settings(
        stt_engine="stub",
        tts_engine="stub",
        vad_engine="energy",
        glossary_llm_repair=repair,
    )
    engines = Engines(new_vad=EnergyVAD, stt=StubSTT(), mt=mt, tts=StubTTS())
    return Pipeline(
        engines, settings, Metrics(), trace.get_tracer("rvt.eval"), llm=llm
    ), settings


def _rate(present: int, expected: int) -> float | None:
    return round(present / expected, 4) if expected else None


async def run_glossary(
    targets: list[str],
    *,
    name: str,
    n: int | None = None,
    llm_repair: bool = True,
    make_translator: Callable[[], Translator],
    llm: LLMProvider | None = None,
    data: Path = DATA,
    runs_dir: Path = Path("runs/eval"),
    results_dir: Path = RESULTS_DIR,
) -> tuple[Path, dict[str, Any]]:
    started = time.time()
    items = load_items(data)[:n] if n else load_items(data)
    translator = make_translator()
    metrics: dict[str, Any] = {}
    settings = None
    for tgt in targets:
        glossary = glossary_for(items, tgt)
        expected = [gl.matching_terms(it.text, glossary) for it in items]
        n_expected = sum(len(e) for e in expected)

        plain = translate_texts(translator, [it.text for it in items], "en", tgt)

        mt = CountingMT(translator)
        pipeline, settings = _pipeline(mt, llm, llm_repair and llm is not None)
        rows = []
        retries = repaired = llm_calls = 0
        present_plain = present_placeholder = present_final = 0
        try:
            for it, terms, base in zip(items, expected, plain, strict=True):
                calls_before = mt.calls
                llm_before = getattr(llm, "calls", 0)
                out, report, _, _ = await pipeline.translate(
                    [it.text], "en", tgt, glossary
                )
                retried = mt.calls - calls_before > 1
                calls = getattr(llm, "calls", 0) - llm_before
                in_plain = [s for s, t in terms.items() if gl.contains(base, t)]
                retries += retried
                repaired += len(report.repaired)
                llm_calls += calls
                present_plain += len(in_plain)
                present_final += len(report.applied)
                present_placeholder += len(report.applied) - len(report.repaired)
                rows.append(
                    {
                        "id": it.id,
                        "domain": it.domain,
                        "source": it.text,
                        "terms": terms,
                        "no_enforcement": base,
                        "no_enforcement_present": in_plain,
                        "enforced": out[0],
                        "applied": report.applied,
                        "missed": report.missed,
                        "repaired": report.repaired,
                        "inline_retry": retried,
                        "llm_calls": calls,
                    }
                )
        finally:
            await pipeline.close()
        path = runs_dir / name / f"glossary-en-{tgt}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        pair: dict[str, Any] = {
            "sentences": len(items),
            "terms_expected": n_expected,
            "no_enforcement": {
                "present": present_plain,
                "adherence": _rate(present_plain, n_expected),
            },
            "placeholders": {
                "present": present_placeholder,
                "adherence": _rate(present_placeholder, n_expected),
                "inline_retries": retries,
            },
        }
        if llm_repair and llm is not None:
            pair["llm_repair"] = {
                "present": present_final,
                "adherence": _rate(present_final, n_expected),
                "repair_calls": llm_calls,
                "repaired_terms": repaired,
            }
        metrics[f"en-{tgt}"] = pair

    meta = run_metadata(
        settings,
        dataset={
            "name": "rvt glossary set (author-written)",
            "licence": "MIT",
            "path": "src/rvt/evaluation/data/glossary_en.jsonl",
            "sentences": len(items),
        },
        llm_model=getattr(llm, "model", None) if llm_repair else None,
        wall_clock_s=round(time.time() - started, 1),
    )
    params = {
        "targets": targets,
        "n": len(items),
        "llm_repair": llm_repair and llm is not None,
        "present": "required translation found in the output, case- and "
        "accent-insensitive (glossary.contains)",
        "placeholders": "adherence before LLM repair (placeholders + inline retry)",
        "outputs": str(runs_dir / name),
    }
    payload = {"meta": meta, "params": params, "metrics": metrics}
    out_path = write_result("glossary", payload, name=name, directory=results_dir)
    return out_path, payload
