# Contributing

The full working agreement is in [`AGENTS.md`](AGENTS.md); decisions are
logged in [`docs/decisions.md`](docs/decisions.md). The short version:

## Setup

```bash
uv sync                                    # core + dev tools (no models)
uv run pytest                              # offline suite: stubs only, ~30 s
uv run ruff check . && uv run ruff format --check . && uv run mypy

# Real models (Apple Silicon: add --extra mlx)
uv sync --extra models --extra mlx --extra eval
uv run pytest -m integration               # one call per real engine
uv run rvt serve                           # http://127.0.0.1:8780
```

Linux has no MLX: use `RVT_STT_ENGINE=faster-whisper` (see `.env.example`).

## Flow

1. Pick or open an issue; say you're on it.
2. Branch, write the code **and offline tests**; keep the PR to one change.
3. Make lint, format, mypy and pytest green locally.
4. Open a PR that links the issue and separates what you verified offline
   from what needs a run on real models.
5. If you change latency or accuracy, rerun the relevant script
   (`rvt loadtest`, `rvt bench stages`, `rvt eval …`), commit the new JSON in
   `benchmarks/results/`, and run `uv run rvt report` to refresh the README.

## Conventions

- Match the surrounding code's style and comment density; comments explain
  *why*, not *what*.
- Engines are blocking functions behind the protocols in
  `src/rvt/engines/base.py`; the pipeline runs them on thread pools.
- Every setting lives in `src/rvt/config.py` with validation, and in
  `.env.example` with a comment.
