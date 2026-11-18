# Working agreement for agents and contributors

This file is the contract every contributor follows, human or AI. Claude Code
and other coding agents read it automatically. Read it before starting work.

## How work flows

```
Issue ─▶ branch + code + offline tests ─▶ PR ─▶ CI (lint, mypy, pytest, docker) ─▶ 🟢
     ─▶ live check on real models if the change touches them ─▶ merge to main
```

- Work is tracked in GitHub Issues. [`ROADMAP.md`](ROADMAP.md) is direction,
  not a task list. Decisions with lasting effect go in
  [`docs/decisions.md`](docs/decisions.md).
- One change per PR. Branch names: `feat/<issue>-slug`, `fix/…`, `docs/…`,
  `perf/…`, `chore/…`.

## Two environments, and the split is real

| | CI / any machine | A machine with the models |
|---|---|---|
| Write code, run `uv run pytest` (stubs, fakes, fakeredis) | ✅ | ✅ |
| `uv run pytest -m integration` (real Whisper, NLLB, Piper, Silero) | ❌ | ✅ |
| Load test, stage benchmarks, accuracy eval | ❌ | ✅ |
| LLM calls through `claude -p` (summary, glossary repair, eval judge) | ❌ | ✅ if signed in |

The offline suite must never need network, models, secrets or a live LLM:
stub engines (`rvt.engines.stub`), a fake `claude` script, `httpx.MockTransport`,
`fakeredis`, `tmp_path`. `tests/conftest.py` points `RVT_CLAUDE_BIN` at a
missing path so a forgotten fake fails instead of calling the real CLI.

## Definition of done (every PR)

1. Offline tests for new logic; `uv run pytest` green. Real-model behaviour
   gets an `@pytest.mark.integration` test.
2. `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy` clean.
3. The PR says what was verified offline and what still needs a run on real
   models (label it `needs-live-check`).
4. **Numbers come from scripts.** Any performance or accuracy claim in the
   README or docs comes from a JSON file in `benchmarks/results/` written by
   `rvt loadtest`, `rvt bench`, or `rvt eval`, and the README table is
   regenerated with `uv run rvt report`. Never type a number by hand; if
   something isn't measured yet, call it a target.
5. Durable decisions go in the repo (`docs/decisions.md`), never only in chat
   or an agent's memory. The next contributor starts with only the repo.
6. No secrets, personal data or third-party proprietary code. `.env` is
   ignored. Datasets and models must be public, with their licence noted.
7. Models: the LLM path uses `claude-code:claude-opus-5-5` by default. Fable
   models are not used (the settings reject them).

## Project map

- `src/rvt/server.py`: FastAPI app, WebSocket sessions, auth, limits, drain.
- `src/rvt/endpointing.py`: turn-taking (VAD state machine).
- `src/rvt/pipeline.py`: STT → MT (glossary) → TTS per turn, stage thread
  pools, cross-session MT batching, spans and metrics.
- `src/rvt/engines/`: VAD, STT, MT, TTS behind the protocols in `base.py`;
  `factory.py` builds them from settings; `stub.py` for tests.
- `src/rvt/{glossary,text,summary,session,llm,telemetry,logs,retry}.py`:
  glossary enforcement, sentence splitting, handover summary, session stores,
  LLM providers, metrics/tracing, JSON logs, backoff.
- `src/rvt/{client,loadtest,bench,report,results}.py`: measuring client, load
  test, stage benchmarks, README report, result files with metadata.
- `src/rvt/evaluation/`: FLORES-200 accuracy eval and glossary adherence.
- `src/rvt/static/`: browser client. `docs/`: protocol, architecture,
  operations, benchmarks, extending, decisions.
