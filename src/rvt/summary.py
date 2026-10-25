"""The handover summary: what was said so far, for whoever takes over the
conversation. Written by the LLM (with retries); if that fails, an extractive
summary is built from the turns themselves so a handover never comes back
empty."""

from __future__ import annotations

import logging

from .languages import get_language
from .llm import LLMError, LLMProvider
from .retry import retry_async
from .session import TurnRecord

_LOG = logging.getLogger(__name__)

_SYSTEM = (
    "You summarise interpreted conversations for the person taking over. Be "
    "factual and brief: who needs what, what was agreed, open questions, any "
    "numbers, dates or names. Never invent details."
)
_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
}
MAX_TURNS_IN_PROMPT = 200


def transcript_text(history: list[TurnRecord]) -> str:
    lines = []
    for rec in history[-MAX_TURNS_IN_PROMPT:]:
        lines.append(
            f"Turn {rec.turn} ({rec.source_lang}→{rec.target_lang}): "
            f"said: {rec.source_text!r} / interpreted: {rec.target_text!r}"
        )
    return "\n".join(lines)


def extractive_summary(history: list[TurnRecord]) -> str:
    if not history:
        return "No turns yet."
    pairs = sorted({f"{r.source_lang}→{r.target_lang}" for r in history})
    first, last = history[0], history[-1]
    parts = [f"{len(history)} turns ({', '.join(pairs)})."]
    parts.append(f"First: “{first.source_text}”")
    if len(history) > 1:
        parts.append(f"Last: “{last.source_text}”")
    return " ".join(parts)


async def summarize(
    history: list[TurnRecord],
    llm: LLMProvider | None,
    language: str = "en",
    retries: int = 2,
) -> tuple[str, str]:
    """(summary, source) where source is ``llm`` or ``extractive``."""
    if not history or llm is None:
        return extractive_summary(history), "extractive"
    name = get_language(language).name
    prompt = (
        f"Summarise this conversation in {name}, in at most 5 short sentences.\n\n"
        + transcript_text(history)
    )
    try:
        result = await retry_async(
            lambda: llm.complete(prompt, system=_SYSTEM, json_schema=_SCHEMA),
            attempts=retries + 1,
            retry_on=(LLMError,),
            what="summary",
        )
        text = str((result.structured or {}).get("summary") or result.text).strip()
        if text:
            return text, "llm"
    except LLMError as exc:
        _LOG.warning("LLM summary failed; using extractive", extra={"error": str(exc)})
    return extractive_summary(history), "extractive"
