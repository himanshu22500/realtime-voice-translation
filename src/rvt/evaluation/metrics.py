"""Scores: corpus chrF++ and BLEU (sacrebleu), sentence chrF, and ASR word
error rate.

WER is computed here (no extra dependency): both sides are normalised
(Unicode NFKC, lowercase, punctuation removed, whitespace collapsed), then
the word-level Levenshtein distance is divided by the reference length,
summed over the corpus."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

# BLEU's default tokenizer splits on spaces and Latin punctuation, which is
# wrong for Devanagari; FLORES-200's SentencePiece tokenizer is the standard
# there (sacrebleu downloads its model once).
_SPM_LANGS = {"hi"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    kept = [" " if unicodedata.category(c).startswith("P") else c for c in text]
    return " ".join("".join(kept).split())


def word_edits(reference: str, hypothesis: str) -> tuple[int, int]:
    """(word edits, reference words) after normalisation."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (r != h),  # substitution / match
                )
            )
        previous = current
    return previous[-1], len(ref)


def wer(references: list[str], hypotheses: list[str]) -> float:
    edits = words = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        e, n = word_edits(ref, hyp)
        edits, words = edits + e, words + n
    return edits / words if words else 0.0


def bleu_tokenizer(target_lang: str) -> str:
    """``flores200`` for languages that need it (if sacrebleu has it), else
    ``13a`` (sacrebleu's default)."""
    if target_lang in _SPM_LANGS:
        try:
            from sacrebleu.tokenizers import tokenizer_spm  # noqa: F401

            return "flores200"
        except ImportError:
            pass
    return "13a"


@dataclass(frozen=True)
class CorpusScores:
    chrf: float  # chrF++ (character n-grams + word bigrams), 0-100
    bleu: float  # 0-100
    bleu_tokenize: str


def corpus_scores(
    hypotheses: list[str], references: list[str], target_lang: str
) -> CorpusScores:
    from sacrebleu.metrics import BLEU, CHRF

    tokenize = bleu_tokenizer(target_lang)
    chrf = CHRF(word_order=2).corpus_score(hypotheses, [references]).score
    bleu = BLEU(tokenize=tokenize).corpus_score(hypotheses, [references]).score
    return CorpusScores(round(chrf, 2), round(bleu, 2), tokenize)


def sentence_chrf(hypothesis: str, reference: str) -> float:
    from sacrebleu.metrics import CHRF

    return round(CHRF(word_order=2).sentence_score(hypothesis, [reference]).score, 2)
