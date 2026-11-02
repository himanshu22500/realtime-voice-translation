from __future__ import annotations

import pytest
from helpers import make_settings
from pydantic import ValidationError

from rvt import retry
from rvt.config import Settings, get_settings
from rvt.languages import UnknownLanguage, get_language

# --- retry -------------------------------------------------------------------------- #


def test_backoff_delays_bounds():
    delays = retry.backoff_delays(6, base=0.5, cap=2.0, seed=7)
    assert len(delays) == 5
    for n, d in enumerate(delays):
        nominal = min(2.0, 0.5 * 2**n)
        assert 0.75 * nominal <= d <= 1.25 * nominal
    assert retry.backoff_delays(1) == []
    assert retry.backoff_delays(4, seed=3) == retry.backoff_delays(4, seed=3)


class Flaky:
    def __init__(self, failures: int, exc: type[Exception] = ValueError) -> None:
        self.failures, self.exc, self.calls = failures, exc, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc(f"fail {self.calls}")
        return "ok"


async def test_retry_async_retries_then_succeeds():
    flaky = Flaky(2)

    async def fn():
        return flaky()

    assert await retry.retry_async(fn, attempts=3, base=0.001) == "ok"
    assert flaky.calls == 3


async def test_retry_async_gives_up():
    flaky = Flaky(5)

    async def fn():
        return flaky()

    with pytest.raises(ValueError, match="fail 3"):
        await retry.retry_async(fn, attempts=3, base=0.001)
    assert flaky.calls == 3


async def test_retry_async_only_retries_listed_errors():
    flaky = Flaky(1, KeyError)

    async def fn():
        return flaky()

    with pytest.raises(KeyError):
        await retry.retry_async(fn, attempts=3, base=0.001, retry_on=(ValueError,))
    assert flaky.calls == 1


def test_retry_sync_retries_then_succeeds():
    flaky = Flaky(1)
    assert retry.retry_sync(flaky, attempts=2, base=0.001) == "ok"
    assert flaky.calls == 2


def test_retry_sync_gives_up():
    flaky = Flaky(9)
    with pytest.raises(ValueError, match="fail 2"):
        retry.retry_sync(flaky, attempts=2, base=0.001, what="download")
    assert flaky.calls == 2


# --- config ------------------------------------------------------------------------- #


def test_defaults_and_language_normalisation():
    s = make_settings(source_lang=" ES ", target_lang="Hi")
    assert (s.source_lang, s.target_lang) == ("es", "hi")
    assert Settings(_env_file=None).llm_model == "claude-code:claude-opus-5-5"


def test_unknown_language_rejected():
    with pytest.raises(ValidationError, match="unsupported language"):
        make_settings(target_lang="xx")


def test_fable_model_rejected():
    with pytest.raises(ValidationError, match="Fable"):
        make_settings(llm_model="claude-code:claude-fable-5-2")


@pytest.mark.parametrize(
    "bad",
    [
        {"port": 0},
        {"hangover_ms": 50},
        {"vad_threshold": 1.0},
        {"max_sessions": 0},
        {"turn_timeout_s": 0},
        {"vad_engine": "nope"},
        {"min_speech_ms": 5000, "max_turn_ms": 4000},
    ],
)
def test_out_of_range_values_rejected(bad):
    with pytest.raises(ValidationError):
        make_settings(**bad)


def test_api_key_set_and_cors_list():
    s = make_settings(api_keys=" a, b ,,a ", cors_origins="https://x.test, *")
    assert s.api_key_set == frozenset({"a", "b"})
    assert s.cors_origin_list == ["https://x.test", "*"]
    assert make_settings().api_key_set == frozenset()
    assert make_settings().cors_origin_list == []


def test_settings_read_env_and_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("RVT_TARGET_LANG=de\nRVT_PORT=9000\n")
    monkeypatch.setenv("RVT_SOURCE_LANG", "fr")
    s = get_settings()
    assert (s.source_lang, s.target_lang, s.port) == ("fr", "de", 9000)
    assert get_settings() is s  # cached


def test_get_language():
    assert get_language(" EN ").name == "English"
    with pytest.raises(UnknownLanguage, match="supported"):
        get_language("xx")
    with pytest.raises(UnknownLanguage):
        get_language(None)  # type: ignore[arg-type]
