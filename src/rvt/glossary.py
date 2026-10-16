"""Glossary enforcement: listed terms must come out translated exactly as given.

Local MT has no constraint decoding, so terms are protected instead:

1. **Placeholders.** Each source term becomes ``[T0]``, ``[T1]``... NLLB copies
   bracketed tokens through untouched (checked for Latin and Devanagari
   targets), then the required translation is put back in.
2. **Inline.** If a placeholder got lost, the sentence is translated again
   with the target term written straight into the source; models tend to
   copy a foreign noun as is.
3. **LLM repair** (opt-in, slow). If the term is still missing, an LLM is
   asked to fix the translation with the glossary.

Every term is then checked in the output, so adherence is a measured number
(``applied`` / ``missed``), not an assumption.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_PLACEHOLDER = re.compile(r"\[\s*[Tt]\s*(\d+)\s*\]")


@dataclass
class Protected:
    text: str
    # placeholder index → (source term, target term)
    terms: dict[int, tuple[str, str]] = field(default_factory=dict)


def _term_pattern(term: str) -> re.Pattern[str]:
    # Whole words only, case-insensitive; "API" must not match "rapid".
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)


def matching_terms(text: str, glossary: dict[str, str]) -> dict[str, str]:
    return {s: t for s, t in glossary.items() if s and _term_pattern(s).search(text)}


def protect(text: str, glossary: dict[str, str]) -> Protected:
    out = Protected(text=text)
    # Longest first, so "purchase order" wins over "order".
    for source in sorted(glossary, key=len, reverse=True):
        pattern = _term_pattern(source)
        if not source or not pattern.search(out.text):
            continue
        index = len(out.terms)
        out.terms[index] = (source, glossary[source])
        out.text = pattern.sub(f"[T{index}]", out.text)
    return out


def restore(translated: str, protected: Protected) -> str:
    def put_back(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if index in protected.terms:
            return protected.terms[index][1]
        return match.group(0)

    return _PLACEHOLDER.sub(put_back, translated)


def inline(text: str, glossary: dict[str, str]) -> str:
    """The source with each glossary term replaced by its required translation."""
    for source in sorted(glossary, key=len, reverse=True):
        if source:
            text = _term_pattern(source).sub(glossary[source], text)
    return text


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def contains(text: str, term: str) -> bool:
    """Whether ``term`` appears in ``text``, ignoring case and accents."""
    return _fold(term) in _fold(text)


def has_placeholders(text: str) -> bool:
    return bool(_PLACEHOLDER.search(text))
