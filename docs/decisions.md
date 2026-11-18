# Decisions

Newest first. Each entry: what was decided, why, and what would change it.
Numbers cited here come from files in `benchmarks/results/`.

## 2026-11-18 — Default port 8780

8765 is a common default and was already taken on the development machine
by another local service. 8780 everywhere: settings, Dockerfile, compose,
Prometheus config, docs.

## 2026-11-18 — Benchmarks record machine load; results are JSON, README is generated

Development happens on a shared machine where other heavy jobs run. A
latency number without the machine's load next to it can't be compared, so
every result file records hardware, versions, git commit, settings, and the
load average, swap use and free memory at the start (and end) of the run
(`rvt.results`). The README results section is regenerated from those files
by `rvt report`; numbers are never typed by hand.

## 2026-11-18 — Graceful shutdown drains before uvicorn closes sockets

On SIGTERM uvicorn immediately closes every WebSocket with 1012, before the
app's lifespan shutdown runs, so an app-level drain would find no sessions
left and in-flight turns were lost. `rvt serve` runs a `uvicorn.Server`
subclass whose first signal triggers `server.drain()`: readiness goes to
503, new turns are refused with `turn_dropped: draining`, queued and running
turns finish (up to `RVT_SHUTDOWN_GRACE_S`), sessions close with 1001, and
only then uvicorn stops. A second signal exits at once.

## 2026-11-18 — A session store outage doesn't stop a conversation

The store (Redis) holds history for the handover summary and lets a session
resume. Losing it must not stop translation: store writes in the turn
worker and in control messages are caught, counted
(`rvt_store_errors_total`), logged, and the change still applies in memory.
`/readyz` reports the store but stays ready without it.

## 2026-11-18 — Separate environment for model runs during development

`uv run` re-syncs `.venv` to the default dependency set, which removes the
model extras while a server may be using them. Model runs use
`UV_PROJECT_ENVIRONMENT=.venv-models uv run --no-sync …` after one
`uv sync --extra models --extra mlx --extra eval` into it.

## 2026-11-18 — Glossary enforcement: placeholders, then inline, then (opt-in) LLM

NLLB has no constrained decoding. Bracketed placeholders (`[T0]`) pass
through NLLB unchanged for Latin and Devanagari targets (checked by hand
before choosing them; numbers and XML-like tags also survived, all-caps
codes sometimes got duplicated). A lost placeholder triggers a second
translation with the required term written into the source. An LLM repair
is available but off by default because it adds seconds. Every term is
checked in the output and reported per turn, so adherence is measured
(`rvt eval glossary`).

## 2026-11-18 — Cross-session continuous batching for MT

CTranslate2 translates a batch of sentences in little more time than one
on the GPU. The MT stage runs one batch at a time; everything that arrives
from any session meanwhile forms the next batch (with a 2 ms window to
catch near-simultaneous requests). Mixed language pairs batch together
because each request carries its own source tokens and target prefix.

## 2026-11-18 — Engines: MLX Whisper, NLLB-200 on CTranslate2, Piper, Silero

- **STT:** `mlx-whisper` (small) on the Apple GPU is the default on Apple
  Silicon; `faster-whisper` (CTranslate2 int8, CPU) is the portable
  fallback and the container default. Chosen after timing both on the same
  utterance; `rvt bench stages` reproduces the comparison
  (`RVT_STT_ENGINE=faster-whisper rvt bench stages --stages stt`).
- **MT:** NLLB-200 distilled 600M, one model for any pair of 200 languages,
  so a live language switch costs nothing. CTranslate2's MPS backend with
  int8 weights / float16 compute on Apple Silicon (as fast as float16 there,
  half the weight memory); CPU int8 elsewhere. Beam size 1 by default
  (latency); configurable. Licence CC-BY-NC-4.0: the default stack is for
  non-commercial use; MarianMT/OPUS models are the commercial-friendly swap.
- **TTS:** Piper (VITS, ONNX), first chunk of a sentence in tens of
  milliseconds on CPU; macOS `say` as the no-download fallback (it writes a
  file per call, so it's an order of magnitude slower).
- **VAD:** Silero v5 ONNX run directly with onnxruntime (the `silero-vad`
  package pulls in PyTorch); WebRTC VAD as the tiny alternative.

## 2026-11-18 — Cascade, not an end-to-end speech model

STT → MT → TTS keeps every stage measurable and swappable, lets the glossary
be enforced on text, and runs on a laptop. The cost is that errors compound
(ASR errors become MT errors); the eval reports ASR WER next to MT scores so
that's visible.

## 2026-11-18 — The LLM goes through the headless Claude Code CLI, off the hot path

`claude -p` uses the machine's existing sign-in: no API keys in the project.
Calls are locked down (no tools, no MCP servers, hooks off, no session
persistence, empty working directory, API-key variables dropped, prompt on
stdin). A call takes seconds, so the real-time loop never waits on it.
Default model `claude-opus-5-5`; Fable models are rejected by the settings.
An optional `anthropic:` provider exists for machines with an API key.
