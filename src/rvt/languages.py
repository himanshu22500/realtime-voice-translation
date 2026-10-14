"""The supported languages, and each engine's name for them.

The API speaks ISO 639-1 codes ("en", "es"). NLLB-200 wants FLORES-200 codes
("eng_Latn"), Whisper wants its own short codes, Piper wants a voice name and
macOS ``say`` wants a voice it has installed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str  # ISO 639-1, used in the API
    name: str
    nllb: str  # FLORES-200 code
    whisper: str
    piper_voice: str  # rhasspy/piper-voices name
    say_voice: str  # macOS voice (ships with the OS or is a free download)


LANGUAGES: dict[str, Language] = {
    lang.code: lang
    for lang in (
        Language("en", "English", "eng_Latn", "en", "en_US-lessac-medium", "Samantha"),
        Language("es", "Spanish", "spa_Latn", "es", "es_ES-davefx-medium", "Mónica"),
        Language("de", "German", "deu_Latn", "de", "de_DE-thorsten-medium", "Anna"),
        Language("fr", "French", "fra_Latn", "fr", "fr_FR-siwis-medium", "Thomas"),
        Language("hi", "Hindi", "hin_Deva", "hi", "hi_IN-pratham-medium", "Lekha"),
        Language("it", "Italian", "ita_Latn", "it", "it_IT-paola-medium", "Alice"),
        Language("pt", "Portuguese", "por_Latn", "pt", "pt_BR-faber-medium", "Luciana"),
    )
}


class UnknownLanguage(ValueError):
    pass


def get_language(code: str) -> Language:
    try:
        return LANGUAGES[code.strip().lower()]
    except (KeyError, AttributeError):
        supported = ", ".join(sorted(LANGUAGES))
        raise UnknownLanguage(
            f"unsupported language {code!r} (supported: {supported})"
        ) from None
