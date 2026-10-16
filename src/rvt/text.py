"""Sentence splitting, so TTS can start on the first sentence."""

from __future__ import annotations

import re

# End of sentence: . ! ? … and the Devanagari danda, then whitespace.
_BOUNDARY = re.compile(r"(?<=[.!?…।])\s+")
MIN_WORDS = 3  # shorter fragments ("Yes." "OK.") are merged into the next one


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _BOUNDARY.split(text.strip()) if p.strip()]
    sentences: list[str] = []
    carry = ""
    for part in parts:
        part = f"{carry} {part}".strip() if carry else part
        if len(part.split()) < MIN_WORDS:
            carry = part
            continue
        sentences.append(part)
        carry = ""
    if carry:
        if sentences:
            sentences[-1] = f"{sentences[-1]} {carry}"
        else:
            sentences.append(carry)
    return sentences
