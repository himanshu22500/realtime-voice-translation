"""Machine translation engines.

- ``NllbTranslator``: NLLB-200 distilled 600M (one model, any pair of 200
  languages) on CTranslate2. On Apple Silicon it runs on the GPU through
  CTranslate2's MPS backend (int8 weights, float16 compute); elsewhere int8
  on the CPU.
  Weights: CC-BY-NC-4.0 (Meta), the pre-converted int8 checkpoint
  ``JustFrederik/nllb-200-distilled-600M-ct2-int8``.
- ``LLMTranslator``: an LLM with the glossary in the prompt. Seconds per call,
  so it's the quality path, not the real-time one.
"""

from __future__ import annotations

import asyncio
import platform
import sys
import threading
from typing import Any

from ..languages import get_language
from ..llm import LLMProvider
from .base import MTRequest


def default_device() -> tuple[str, str]:
    """(device, compute_type): on Apple Silicon the GPU (MPS) with int8
    weights and float16 compute (as fast as float16 there, half the weight
    memory); elsewhere CPU int8."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps", "int8_float16"
    return "cpu", "int8"


class NllbTranslator:
    name = "nllb"
    native_glossary = False

    def __init__(
        self,
        model: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8",
        *,
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 1,
        threads: int = 2,
    ) -> None:
        self.model_id = model
        auto_device, auto_type = default_device()
        self.device = auto_device if device == "auto" else device
        self.compute_type = auto_type if compute_type == "auto" else compute_type
        self.beam_size = beam_size
        self.threads = threads
        self._lock = threading.Lock()
        self._translator: Any = None
        self._sp: Any = None

    def _load(self) -> None:
        with self._lock:
            if self._translator is not None:
                return
            import ctranslate2
            import sentencepiece as spm
            from huggingface_hub import snapshot_download

            path = snapshot_download(self.model_id)
            self._sp = spm.SentencePieceProcessor(
                model_file=f"{path}/sentencepiece.bpe.model"
            )
            self._translator = ctranslate2.Translator(
                path,
                device=self.device,
                compute_type=self.compute_type,
                intra_threads=self.threads,
            )

    def translate(self, requests: list[MTRequest]) -> list[str]:
        if not requests:
            return []
        self._load()
        sources, prefixes = [], []
        for req in requests:
            src, tgt = get_language(req.source_lang), get_language(req.target_lang)
            tokens = self._sp.encode(req.text, out_type=str)
            sources.append([src.nllb, *tokens, "</s>"])
            prefixes.append([tgt.nllb])
        longest = max(len(s) for s in sources)
        results = self._translator.translate_batch(
            sources,
            target_prefix=prefixes,
            beam_size=self.beam_size,
            # A runaway decode (repetition loops) can't take forever.
            max_decoding_length=min(512, 2 * longest + 16),
            repetition_penalty=1.1,
        )
        # hypotheses[0][0] is the target language token.
        return [self._sp.decode(r.hypotheses[0][1:]) for r in results]


_LLM_SYSTEM = (
    "You are a professional interpreter's translation engine. Translate the "
    "user's sentences faithfully and naturally, as spoken language. If a "
    "glossary is given, every glossary term that occurs must be translated "
    "exactly as the glossary says. Return only the translations."
)
_LLM_SCHEMA = {
    "type": "object",
    "properties": {"translations": {"type": "array", "items": {"type": "string"}}},
    "required": ["translations"],
}


def llm_translation_prompt(requests: list[MTRequest]) -> str:
    lines = []
    for i, req in enumerate(requests):
        src = get_language(req.source_lang).name
        tgt = get_language(req.target_lang).name
        glossary = (
            "; glossary: "
            + "; ".join(f'"{s}" → "{t}"' for s, t in req.glossary.items())
            if req.glossary
            else ""
        )
        lines.append(f"{i + 1}. [{src} → {tgt}{glossary}] {req.text}")
    return (
        "Translate each numbered sentence. Return a JSON object whose "
        "`translations` array has one translation per sentence, in order.\n\n"
        + "\n".join(lines)
    )


class LLMTranslator:
    """Translation through an LLM provider, glossary in the prompt.

    Engine calls run on worker threads, so each call gets its own event loop."""

    name = "llm"
    native_glossary = True

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def translate(self, requests: list[MTRequest]) -> list[str]:
        if not requests:
            return []
        result = asyncio.run(
            self.provider.complete(
                llm_translation_prompt(requests),
                system=_LLM_SYSTEM,
                json_schema=_LLM_SCHEMA,
            )
        )
        translations = list((result.structured or {}).get("translations") or [])
        if len(translations) != len(requests):
            raise RuntimeError(
                f"LLM returned {len(translations)} translations "
                f"for {len(requests)} sentences"
            )
        return [str(t).strip() for t in translations]
