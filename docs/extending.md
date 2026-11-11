# Extending

Every stage of the cascade is an interface with several implementations, and
each is chosen by a setting. This page covers adding an engine, a language,
and an LLM provider. Run `uv run pytest`, `uv run ruff check .` and
`uv run mypy` before sending a change.

## Engines (VAD, STT, MT, TTS)

### 1. Implement the Protocol

The interfaces are `typing.Protocol`s in `src/rvt/engines/base.py`, so an
engine doesn't inherit from anything; it only needs the right attributes and
methods.

| Stage | Protocol | Must provide |
|---|---|---|
| VAD | `VAD` | `frame_samples: int`; `speech_prob(frame: bytes) -> float` for one frame of `frame_samples` 16 kHz PCM16 samples |
| STT | `STT` | `name: str`; `transcribe(audio: np.ndarray, language: str \| None) -> Transcript` (16 kHz float32 mono; `language` None means detect) |
| MT | `Translator` | `name: str`; `native_glossary: bool`; `translate(requests: list[MTRequest]) -> list[str]`, one output per request, in order |
| TTS | `TTS` | `name: str`; `synthesize(text: str, language: str) -> Iterator[AudioChunk]` (PCM16 mono bytes plus their sample rate) |

Things the pipeline relies on:

- **Calls are blocking and run on worker threads.** STT, MT and TTS calls go
  through a thread pool per stage (`RVT_STT_WORKERS`, `RVT_MT_WORKERS`,
  `RVT_TTS_WORKERS`), and one engine instance is shared by every session.
  Guard anything that isn't thread-safe with a `threading.Lock`, as the
  existing engines do, and load models lazily under that lock.
- **VAD runs on the event loop** and is called for every frame of every
  session, so it must take microseconds. It is stateful: the server builds
  one instance per session through `Engines.new_vad`, so keep per-stream state
  on the instance and share heavy objects (like the ONNX session in
  `SileroVAD`) between instances.
- **MT gets batches** mixing sessions and language pairs (`MTBatcher` batches
  across sessions). Language codes are ISO 639-1; map them with
  `languages.get_language()`.
- **Glossaries.** If `native_glossary` is False, the pipeline enforces the
  glossary itself with placeholders (`glossary.py`) and `MTRequest.glossary`
  can be ignored. Set it to True only if the engine applies
  `MTRequest.glossary` itself (as `LLMTranslator` does through the prompt).
- **TTS chunks.** Yield audio as soon as it exists; the existing engines cut
  it into 100 ms chunks (`tts._chunks`). The pipeline collects one sentence's
  chunks and sends them, and reports `sample_rate` to the client in
  `audio_start`.
- **Warm-up.** `Engines.warmup()` runs each engine once at startup, so
  loading inside the first call is fine: the server isn't ready until it's
  done.
- **Optional dependencies.** Import model libraries inside the engine (in
  `__init__`, the first call, or the factory branch), not at module top
  level, so the offline test suite and the base install don't need them. Put
  the packages in an optional extra in `pyproject.toml`.

### 2. Register it

1. Add the engine's name to the `Literal` of the matching setting in
   `src/rvt/config.py` (`vad_engine`, `stt_engine`, `mt_engine` or
   `tts_engine`), so an unknown value fails validation at startup. Add any
   new settings it needs there too, and document them in `.env.example`.
2. Add a branch to the matching function in `src/rvt/engines/factory.py`
   (`make_vad_factory`, `make_stt`, `make_mt`, `make_tts`), importing the
   engine module inside the branch. `make_vad_factory` returns a zero-argument
   callable that makes a new VAD (use `functools.partial` for arguments).
3. Add an offline test. Tests use the stub engines in
   `src/rvt/engines/stub.py` and never load real models; mock the model
   library in a unit test of the engine itself, and mark tests that need the
   real model with `@pytest.mark.integration`.

## Languages

Languages are listed once, in `src/rvt/languages.py`. Each `Language` holds
the ISO 639-1 code the API uses and every engine's own name for it:

```python
# code, name, NLLB, Whisper, Piper voice, macOS `say` voice
Language("nl", "Dutch", "nld_Latn", "nl", "nl_NL-mls-medium", "Xander")
```

| Field | Where to look it up |
|---|---|
| `nllb` | The FLORES-200 code NLLB-200 uses (`<iso639-3>_<script>`), from the NLLB model card |
| `whisper` | Whisper's language code (the keys of `whisper.tokenizer.LANGUAGES`) |
| `piper_voice` | A voice in [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices), named `<lang>_<REGION>-<name>-<quality>`; `tts.piper_voice_files()` derives the file paths from the name |
| `say_voice` | A voice installed on macOS (`say -v '?'` lists them) |

Adding the entry is enough: settings validation, `/v1/languages`, the
`start`/`config` messages and every engine pick it up. Check that the Piper
voice downloads and that STT, MT and TTS produce sensible output for the new
language before relying on it; quality varies a lot between languages.

## LLM providers

The LLM (glossary repair, `RVT_MT_ENGINE=llm`, handover summaries) is behind
`LLMProvider` in `src/rvt/llm.py`:

```python
class LLMProvider(Protocol):
    model: str

    async def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult: ...
```

- Return `LLMResult(text=..., structured=...)`. When `json_schema` is given,
  `structured` must be the parsed object matching it; callers read fields
  from it.
- Raise `LLMError` for every failure (network, timeout, bad output), not
  provider-specific exceptions: callers retry on it and fall back (the
  summary becomes an extractive one; glossary repair keeps the draft).
- Pass the model name through `check_model()` in `__init__`.
- Prompts carry what callers said, so treat them as untrusted input: don't
  give the model tools or anything that acts on the machine.

Then register a prefix in `make_provider()`: model strings are
`<prefix>:<model>` (today `claude-code:` and `anthropic:`), and
`RVT_LLM_MODEL` selects one. If the provider needs credentials, read them from
the environment in `__init__` and raise `LLMError` when they're missing; the
server treats the LLM as optional and starts without one. Test it offline the
way `AnthropicAPIProvider` is tested, with an `httpx.MockTransport` (or a fake
binary for a CLI-based provider).
