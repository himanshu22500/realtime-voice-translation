from __future__ import annotations

import fakeredis
import pytest
from helpers import FakeLLM

from rvt import retry
from rvt.llm import LLMError, LLMResult
from rvt.session import (
    MemorySessionStore,
    RedisSessionStore,
    SessionState,
    TurnRecord,
    make_store,
)
from rvt.summary import extractive_summary, summarize, transcript_text


@pytest.fixture(params=["memory", "redis"])
def store(request):
    if request.param == "memory":
        return MemorySessionStore()
    return RedisSessionStore(fakeredis.FakeAsyncRedis(), ttl=600)


def record(turn: int, text: str = "hello", **kw) -> TurnRecord:
    values = {
        "turn": turn,
        "source_lang": "en",
        "target_lang": "es",
        "source_text": text,
        "target_text": f"({text})",
    }
    values.update(kw)
    return TurnRecord(**values)


# --- session stores ----------------------------------------------------------------- #


async def test_store_round_trip(store):
    state = SessionState(source_lang="en", target_lang="de")
    state.glossaries["en-de"] = {"invoice": "Rechnung"}
    assert await store.load(state.id) is None
    await store.save(state)
    loaded = await store.load(state.id)
    assert loaded == state
    assert loaded.glossary() == {"invoice": "Rechnung"}
    # A loaded copy is independent of the stored one.
    loaded.glossaries["en-de"]["x"] = "y"
    assert (await store.load(state.id)).glossary() == {"invoice": "Rechnung"}


async def test_store_history_and_delete(store):
    assert await store.history("s1") == []
    await store.append_turn("s1", record(1, "one"))
    await store.append_turn("s1", record(2, "two"))
    await store.save(SessionState(id="s1"))
    history = await store.history("s1")
    assert [r.source_text for r in history] == ["one", "two"]
    await store.delete("s1")
    assert await store.history("s1") == []
    assert await store.load("s1") is None


async def test_redis_store_sets_ttl():
    client = fakeredis.FakeAsyncRedis()
    store = RedisSessionStore(client, ttl=120)
    await store.save(SessionState(id="abc"))
    await store.append_turn("abc", record(1))
    for key in ("rvt:session:abc", "rvt:history:abc"):
        ttl = await client.ttl(key)
        assert 0 < ttl <= 120


async def test_redis_store_shared_between_processes():
    server = fakeredis.FakeServer()
    a = RedisSessionStore(fakeredis.FakeAsyncRedis(server=server))
    b = RedisSessionStore(fakeredis.FakeAsyncRedis(server=server))
    await a.save(SessionState(id="x", target_lang="fr"))
    assert (await b.load("x")).target_lang == "fr"


def test_session_state_defaults():
    s = SessionState()
    assert len(s.id) == 12 and s.pair == "en-es" and s.glossary() == {}
    assert SessionState().id != s.id


def test_make_store():
    assert isinstance(make_store(""), MemorySessionStore)
    redis_store = make_store("redis://localhost:6390/0", ttl=99)
    assert isinstance(redis_store, RedisSessionStore) and redis_store.ttl == 99


# --- summary ------------------------------------------------------------------------ #


def test_transcript_text_and_extractive():
    history = [record(1, "I lost my card"), record(2, "Please block it")]
    text = transcript_text(history)
    assert "Turn 1 (en→es): said: 'I lost my card'" in text
    assert text.count("\n") == 1
    summary = extractive_summary(history)
    assert summary.startswith("2 turns (en→es).")
    assert "First: “I lost my card”" in summary and "Last: “Please block it”" in summary
    assert "Last:" not in extractive_summary(history[:1])
    assert extractive_summary([]) == "No turns yet."


async def test_summary_from_llm():
    fake = FakeLLM(LLMResult(text="", structured={"summary": " They lost a card. "}))
    text, source = await summarize([record(1)], fake, "es")
    assert (text, source) == ("They lost a card.", "llm")
    call = fake.calls[0]
    assert "in Spanish" in call["prompt"] and "said: 'hello'" in call["prompt"]
    assert call["schema"]["required"] == ["summary"]


async def test_summary_uses_text_when_no_structured_output():
    text, source = await summarize([record(1)], FakeLLM(LLMResult(text="plain")))
    assert (text, source) == ("plain", "llm")


async def test_summary_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(retry, "backoff_delays", lambda n, *a, **k: [0.0] * (n - 1))
    fake = FakeLLM(LLMError("flaky"), LLMResult(text="", structured={"summary": "ok"}))
    assert await summarize([record(1)], fake, retries=1) == ("ok", "llm")
    assert len(fake.calls) == 2


async def test_summary_falls_back_to_extractive():
    fake = FakeLLM(LLMError("down"))
    text, source = await summarize([record(1, "hi")], fake, retries=0)
    assert source == "extractive" and "1 turns" in text


async def test_summary_empty_reply_falls_back():
    fake = FakeLLM(LLMResult(text="  ", structured={"summary": ""}))
    assert (await summarize([record(1)], fake))[1] == "extractive"


async def test_summary_without_history_or_llm():
    fake = FakeLLM(LLMResult(text="x"))
    assert await summarize([], fake) == ("No turns yet.", "extractive")
    assert fake.calls == []
    assert (await summarize([record(1)], None))[1] == "extractive"
