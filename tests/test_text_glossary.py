from __future__ import annotations

from rvt import glossary as gl
from rvt.text import split_sentences

# --- glossary ----------------------------------------------------------------------- #


def test_protect_and_restore():
    p = gl.protect("Send the invoice to Acme today.", {"invoice": "factura"})
    assert p.text == "Send the [T0] to Acme today."
    assert p.terms == {0: ("invoice", "factura")}
    assert gl.restore("Envía la [T0] a Acme hoy.", p) == "Envía la factura a Acme hoy."


def test_restore_tolerates_mangled_placeholders_and_unknown_indexes():
    p = gl.protect("the invoice", {"invoice": "factura"})
    assert gl.restore("la [ t0 ]", p) == "la factura"
    assert gl.restore("la [T7]", p) == "la [T7]"


def test_protect_longest_term_first():
    glossary = {"order": "pedido", "purchase order": "orden de compra"}
    p = gl.protect("The purchase order and the order.", glossary)
    assert p.text == "The [T0] and the [T1]."
    assert p.terms == {0: ("purchase order", "orden de compra"), 1: ("order", "pedido")}
    restored = gl.restore(p.text, p)
    assert restored == "The orden de compra and the pedido."


def test_terms_match_whole_words_only_case_insensitive():
    glossary = {"API": "API"}
    assert gl.protect("a rapid test", glossary).terms == {}
    assert gl.matching_terms("a rapid test", glossary) == {}
    assert gl.matching_terms("the api is up", glossary) == {"API": "API"}
    assert gl.protect("Call the api.", glossary).text == "Call the [T0]."


def test_empty_terms_are_ignored():
    assert gl.protect("hello", {"": "x"}).terms == {}
    assert gl.matching_terms("hello", {"": "x"}) == {}
    assert gl.inline("hello", {"": "x"}) == "hello"


def test_contains_ignores_case_and_accents():
    assert gl.contains("La CANCION es buena", "canción")
    assert gl.contains("la canción", "CANCION")
    assert not gl.contains("la canción", "cantar")


def test_inline_writes_target_terms_into_source():
    glossary = {"order": "pedido", "purchase order": "orden de compra"}
    assert (
        gl.inline("Check the purchase order.", glossary) == "Check the orden de compra."
    )


def test_has_placeholders():
    assert gl.has_placeholders("x [T3] y")
    assert gl.has_placeholders("x [ t 12 ] y")
    assert not gl.has_placeholders("x [Tx] y")


# --- sentence splitting ------------------------------------------------------------- #


def test_split_sentences_basic():
    assert split_sentences(
        "I need a new card. It was stolen yesterday! Can you help?"
    ) == [
        "I need a new card.",
        "It was stolen yesterday!",
        "Can you help?",
    ]


def test_split_sentences_merges_short_fragments_forward():
    assert split_sentences("Yes. I will be there soon.") == [
        "Yes. I will be there soon."
    ]


def test_split_sentences_trailing_fragment_joins_the_last_sentence():
    assert split_sentences("I will be there soon. OK.") == ["I will be there soon. OK."]


def test_split_sentences_only_short():
    assert split_sentences("Yes. OK.") == ["Yes. OK."]
    assert split_sentences("   ") == []


def test_split_sentences_hindi_danda():
    text = "मैं घर जा रहा हूँ। तुम कहाँ हो भाई?"
    assert split_sentences(text) == ["मैं घर जा रहा हूँ।", "तुम कहाँ हो भाई?"]


def test_split_sentences_ellipsis():
    assert split_sentences("Well that is odd… Let me check again.") == [
        "Well that is odd…",
        "Let me check again.",
    ]
