# Decisions

Newest first. Each entry: what was decided, why, and what would change it.
Numbers cited here come from files in `benchmarks/results/`.

## 2026-12-07 — STT spill-over to the CPU: built, measured, off by default

**Profile** (`loadtest-default-stack.json`, 1/4/8/16 sessions, 4 turns,
load avg ~3): one session p50 1,136 ms. From 8 sessions the STT queue grows
(mean 303 ms at 8, 1,312 ms at 16) and so does MT *compute* (313 → 1,660 ms
mean) while MT batches stay small (1.5–3): Whisper (MLX) and NLLB
(CTranslate2 MPS) take turns on one GPU, so the GPU, not a queue policy, is
the limit.

**Tried:** `RVT_STT_SPILLOVER=faster-whisper`: a turn that finds MLX busy
decodes on faster-whisper small on the CPU (`SpilloverSTT`, two STT workers,
`rvt_stt_turns_total{engine}`). **Measured** (`loadtest-stt-spillover.json`,
same command, run right after): only 4/32 and 5/64 turns spilled; STT queue
fell (303 → 49 ms at 8 sessions) and MT got faster, but the spilled decodes
were slow on the shared CPU (STT compute p95 4.3 s at 8 sessions) and Piper
TTS, also on the CPU, slowed (first chunk mean 85 → 658 ms at 8). p95 got
worse: 4.2 → 5.2 s at 8, 7.0 → 9.2 s at 16. So it stays off; the code stays
for hosts with spare CPU cores. **Would change it:** a host with idle CPU
cores, or Piper moved off the CPU. The real fixes are batched Whisper
decoding or STT and MT on separate devices (roadmap); until then, size at
≤ 4 sessions per process for p95 under 2 s on this machine.

## 2026-12-07 — VAD stays on the event loop by default

`loadtest-vad-loop.json` vs `loadtest-vad-pool.json` (stub models, Silero
VAD, 16/32/48 sessions): p95 617/603/604 ms vs 617/606/603 ms, 100%
completion both. Silero on 32 ms frames is cheap enough that a thread pool
buys nothing at this scale, so `RVT_VAD_WORKERS=0` is the default; the pool
is there for larger hosts. Earlier runs that "collapsed" at 32 sessions were
the single-process load generator falling behind real time, which is why
`rvt loadtest --workers` spreads sessions over processes.

## 2026-12-07 — Phone audio: the VAD, not the ASR, loses the speech

The eval's phone condition (8 kHz, 300–3400 Hz, μ-law, noise) completes 62%
of sentences with WER 62% (`eval-flores-devtest.json`). Silero at 16 kHz,
threshold 0.5, rates much of the band-limited speech below threshold, so
turns are missed or lose their first words. Next: a lower threshold or
Silero at 8 kHz for phone sessions, or WebRTC VAD, re-measured with the same
eval.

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
  fallback and the container default. MLX keeps the CPU free for Piper and
  the VAD; `rvt bench stages --stages stt` times either engine
  (`RVT_STT_ENGINE=faster-whisper`), and the spill-over entry above shows
  faster-whisper on this machine's shared CPU under load.
- **MT:** NLLB-200 distilled 600M, one model for any pair of 200 languages,
  so a live language switch costs nothing. CTranslate2's MPS backend with
  int8 weights / float16 compute on Apple Silicon (as fast as float16 there,
  half the weight memory); CPU int8 elsewhere. Beam size 1 by default
  (latency); configurable. Licence CC-BY-NC-4.0: the default stack is for
  non-commercial use; MarianMT/OPUS models are the commercial-friendly swap.
- **TTS:** Piper (VITS, ONNX), first chunk of a sentence in 64 ms mean at
  one session (`loadtest-default-stack.json`); macOS `say` as the no-download fallback (it writes a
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
