# realtime-voice-translation

[![CI](https://github.com/himanshu22500/realtime-voice-translation/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu22500/realtime-voice-translation/actions/workflows/ci.yml)

Real-time **speech-to-speech translation** over a WebSocket. Someone speaks
English into a microphone or a phone line; the other side hears Spanish (or
Hindi, or German...) a moment after they stop talking.

The whole loop runs on one machine: voice-activity detection, speech
recognition, machine translation and speech synthesis, with no cloud API key.
An LLM (through the headless Claude Code CLI) stays off the real-time path: it
writes a summary when a conversation is handed over, can repair glossary
misses, and judges the accuracy eval.

> Every performance number in this README comes from a script in this repo
> and is generated from its JSON output by `uv run rvt report`, with the
> command, the hardware and the machine's load next to it. Anything not
> measured is labelled **target**.

## Why this is hard

**The latency budget.** People expect an interpreter to start talking about a
second after they finish. That second is shared by everything in the chain:

| Stage | What it costs | Target |
|---|---|---|
| Endpointing | VAD must hear *some* silence to know the speaker finished | 300–500 ms |
| Speech-to-text | decode the whole utterance once it's over | ≤ 300 ms |
| Translation | one sentence through a 600M-parameter model | ≤ 200 ms |
| Text-to-speech | only the **first** sentence has to be ready | ≤ 100 ms |
| Network + playback | 20 ms frames, no big buffers | ≤ 50 ms |
| **End of speech → first translated audio byte** | | **≤ 1.2 s p50 (target)** |

Each stage starts the moment the previous one has *something*: TTS speaks
sentence one while later sentences are still being synthesised.

**Turn-taking.** "Has the speaker finished?" is a guess. Wait too little and a
pause mid-sentence cuts them off, so half a thought gets translated. Wait too
long and the budget is gone before any model runs. The endpointer is a VAD
state machine with a start threshold and hysteresis, a minimum speech length,
a silence hangover, pre-roll and a hard cap on turn length.

**Phone-quality audio.** Calls are 8 kHz, band-limited to 300–3400 Hz, μ-law
compressed and noisy. Models trained on clean 16 kHz audio degrade on it. The
eval plays the same sentences clean and through a simulated phone channel, so
the gap is measured instead of guessed.

**Concurrency on one box.** Many sessions share one STT model, one MT model
and the TTS voices, and the GPU serialises inference. Under load the queue in
front of a model, not the model, decides the p95. Every stage reports its
queue wait separately from its compute time, which is how the load test
finds the bottleneck.

## Architecture

```mermaid
flowchart LR
    subgraph Client["Client (browser / phone bridge / load generator)"]
        MIC["Mic, 16 kHz PCM16<br/>20 ms frames"] --> WSOUT((WebSocket))
        WSIN((WebSocket)) --> SPK["Playback<br/>PCM16 chunks"]
    end

    subgraph Server["FastAPI server: one receive loop + one turn worker per session"]
        direction LR
        WSOUT --> FR["Reframer"] --> VAD["VAD endpointer<br/>Silero ONNX / WebRTC"]
        VAD -- "turn audio" --> Q[["Bounded turn queue<br/>(backpressure)"]]
        Q --> STT["STT<br/>mlx-whisper / faster-whisper"]
        STT --> MT["MT: NLLB-200 on CTranslate2<br/>batched across sessions<br/>+ glossary placeholders"]
        MT -. "glossary miss (opt-in)" .-> LLM["LLM repair<br/>claude -p"]
        MT --> TTS["TTS per sentence<br/>Piper / macOS say"]
        TTS -- "first sentence first" --> WSIN
        STORE[("Session store<br/>memory / Redis")]
        VAD & STT & MT & TTS -. "OTel span per stage" .-> OBS["Prometheus /metrics<br/>per-turn timings, JSON logs"]
        Server -. "handover" .-> SUM["Summary<br/>claude -p"]
    end
```

Binary WebSocket messages are PCM16 audio in both directions; text messages
are JSON control and events (`config`, `glossary`, `transcript`,
`translation`, `audio_start`, `turn_metrics`, `summary`…). Full protocol:
[`docs/protocol.md`](docs/protocol.md). Internals:
[`docs/architecture.md`](docs/architecture.md).

## Features

- **Streaming WebSocket API**: 16 kHz PCM in, translated PCM out, per-turn
  events and timings; a browser client at `/` (mic → WebSocket → playback,
  half-duplex echo guard, live latency per turn).
- **Turn-taking** with Silero VAD (ONNX) or WebRTC VAD; push-to-talk
  `end_turn` too.
- **Per-session language pair**, switchable live mid-conversation; any pair of
  the supported languages (English, Spanish, German, French, Hindi, Italian,
  Portuguese), since one NLLB-200 model covers them all.
- **Glossary enforcement**: listed terms are translated exactly as specified
  (placeholders → inline retry → optional LLM repair), and every turn reports
  which terms were applied or missed.
- **Handover summary** of the conversation so far, by the LLM, with an
  extractive fallback so a handover never comes back empty.
- **Observability**: an OpenTelemetry span per stage (`turn`, `vad.endpoint`,
  `stt`, `mt`, `tts`), Prometheus `/metrics` (end-of-speech → first audio,
  stage queue/compute, MT batch size, event-loop lag, shed/timeout turns),
  structured JSON logs.
- **Production behaviour**: validated config from env, API-key auth (header,
  bearer or query for browsers), CORS allow-list, `/healthz` and `/readyz`
  (models loaded, store reachable, draining), graceful drain on SIGTERM,
  per-turn timeouts, bounded queues that shed load instead of growing
  latency, a session cap, idle timeouts, message size limits, retries with
  backoff for LLM calls and downloads.
- **Optional Redis** session store: resume a session by id after a
  reconnect, across server processes; outages degrade, not fail.
- **Packaging**: multi-stage non-root Docker image, compose file with Redis
  and Prometheus (plus alert rules), CI with ruff, mypy, pytest + coverage
  and an image build with a container smoke test.

## Quickstart

```bash
git clone https://github.com/himanshu22500/realtime-voice-translation
cd realtime-voice-translation

# Apple Silicon (MLX Whisper on the GPU). On Linux drop `--extra mlx` and set
# RVT_STT_ENGINE=faster-whisper (see .env.example).
uv sync --extra models --extra mlx --extra eval

# Start the server. The first start downloads the models (Whisper small,
# NLLB-200 600M int8, Piper voices, Silero VAD) into the Hugging Face cache.
uv run --extra models --extra mlx rvt serve
curl -s http://127.0.0.1:8780/readyz        # 200 once models are loaded

# Talk to it: open the browser client, pick languages, press Start.
open http://127.0.0.1:8780
```

No models? `uv run rvt serve --stub` runs the whole protocol with stub
engines (a tone instead of speech), which is what the offline tests use.

Docker (Linux engines: faster-whisper, NLLB on CPU, Piper):

```bash
docker compose up --build        # rvt on :8780, Redis, Prometheus on :9090
```

### Measure it yourself

```bash
uv run rvt loadtest-audio                                   # 20 test clips via `say`
uv run --extra models --extra mlx rvt loadtest --sessions 1,4,8,16 --turns 6
uv run --extra models --extra mlx rvt bench stages          # server stopped
uv run --extra models --extra mlx rvt eval flores --pairs en-es --n 100
uv run rvt report                                           # refresh the tables below
```

Method and caveats: [`docs/benchmarks.md`](docs/benchmarks.md),
[`docs/eval.md`](docs/eval.md).

## Results

<!-- results:start -->
_Generated by `uv run rvt report` from `benchmarks/results/`. Method: [docs/benchmarks.md](docs/benchmarks.md)._

No results yet.
<!-- results:end -->

## Design decisions

The full log with reasons is in [`docs/decisions.md`](docs/decisions.md).

- **Cascade, not end-to-end.** STT → MT → TTS, each swappable and measurable
  on its own; the glossary can be enforced on text; errors compound, so the
  eval reports ASR WER next to translation scores.
- **One multilingual MT model.** NLLB-200 (600M, int8 weights on
  CTranslate2; the Apple GPU through its MPS backend) translates between any
  of 200 languages, so switching languages mid-call costs nothing.
- **Batch across sessions.** The MT stage runs continuously batched: while
  one batch is on the GPU, requests from every other session queue up and go
  together in the next one.
- **The LLM is off the hot path.** A `claude -p` call takes seconds; the
  real-time loop never waits on one. It's used for the handover summary,
  opt-in glossary repair and the eval judge, locked down (no tools, no MCP,
  no hooks, prompt on stdin).
- **Stream the first sentence.** The translation is split into sentences and
  audio goes out as soon as the first one is synthesised.
- **Measure from the client, separate queue from compute.** The headline
  latency includes endpointing, queueing and the network; every stage's
  queue wait is reported apart from its compute so bottlenecks are visible.
- **Shed, don't queue forever.** Each session's turn queue is bounded; under
  overload a turn is dropped with a reason rather than answered ten seconds
  late.

## Documentation

| | |
|---|---|
| [`docs/protocol.md`](docs/protocol.md) | WebSocket protocol |
| [`docs/architecture.md`](docs/architecture.md) | components, session lifecycle, concurrency, failure modes |
| [`docs/operations.md`](docs/operations.md) | runbook: deploy, configure, scale, alert, troubleshoot |
| [`docs/benchmarks.md`](docs/benchmarks.md) | how the numbers are measured and reproduced |
| [`docs/eval.md`](docs/eval.md) | accuracy eval method |
| [`docs/extending.md`](docs/extending.md) | adding engines, languages, LLM providers |
| [`docs/decisions.md`](docs/decisions.md) | decision log |
| [`AGENTS.md`](AGENTS.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`ROADMAP.md`](ROADMAP.md) | how to contribute, direction |

## Roadmap

- [x] Core pipeline: VAD endpointing, STT, MT, TTS behind interfaces, offline tests
- [x] FastAPI WebSocket server, per-session language pair, live switching
- [x] Glossary enforcement and handover summary (Claude Code CLI provider)
- [x] OpenTelemetry span per stage, Prometheus `/metrics`, per-turn timings
- [x] Optional Redis session store
- [x] Browser client: mic → WebSocket → playback
- [x] Auth, CORS, health/readiness, graceful drain, limits, backpressure
- [x] Docker image, compose, CI gates (ruff, mypy, coverage, image build)
- [x] Load test with per-stage profile; accuracy eval on FLORES-200
- [ ] STT partials during speech; adaptive hangover
- [ ] Barge-in: stop playback when the listener starts talking
- [ ] Telephony bridge (Twilio Media Streams / SIP, 8 kHz μ-law)

More in [`ROADMAP.md`](ROADMAP.md).

## Licences

Code: MIT. Models and data keep their own licences:

| Component | Licence |
|---|---|
| NLLB-200 distilled 600M (Meta), CTranslate2 int8 conversion | CC-BY-NC-4.0: **non-commercial**; swap in MarianMT/OPUS models for commercial use |
| Whisper (OpenAI), MLX conversion | MIT |
| Piper voices (rhasspy/piper-voices) | per voice, see each voice's model card |
| Silero VAD v5 | MIT |
| FLORES-200 (eval data) | CC-BY-SA-4.0 |
| Load-test and glossary sentences in this repo | MIT (written for this project) |
