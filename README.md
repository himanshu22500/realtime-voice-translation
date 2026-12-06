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
# with the server running (rvt serve), from a second terminal:
uv run rvt loadtest --sessions 1,4,8,16 --turns 4 --ramp-s 4 --workers 2 \
  --name default-stack
uv run --extra models --extra mlx --extra eval rvt eval flores \
  --pairs en-es,en-de,en-hi,es-en --n 50 --scale en-es:clean=100,en-es:phone=50
uv run --extra models --extra eval rvt eval glossary --targets es,de,hi --no-llm-repair
uv run rvt report                                           # refresh the tables below
```

Method and caveats: [`docs/benchmarks.md`](docs/benchmarks.md),
[`docs/eval.md`](docs/eval.md).

## Results

**Scale of these numbers.** Small and stated: the load test runs 1–16
concurrent sessions × 4 turns each on one laptop (Apple M5, 16 GB) shared
with other jobs; the accuracy eval runs 50–100 FLORES-200 sentences per pair,
with the LLM judge on 50. Every table below carries its command; each
benchmark takes `--sessions`/`--turns`/`--n` to scale up, and the eval
reuses its cache when it does.

**What they say.**

- **One session, end of speech → first translated audio: p50 1,136 ms,
  p95 1,577 ms** (client-measured, en→es, real models). About 500 ms of
  that is the VAD hangover by design; STT, MT and TTS take ~276, ~313 and
  ~64 ms (mean).
- **Up to 4 sessions per process stay under 2 s p95** (1,900 ms); at 8 the
  p95 is 4.2 s and at 16 it's 7.0 s, all turns still completed. The profile
  shows why: STT queue wait grows from 0 to 1.3 s and MT compute from 313 ms
  to 1.7 s, because Whisper and NLLB share one GPU.
- **Spill-over to the CPU did not fix it** (second table): with
  `RVT_STT_SPILLOVER=faster-whisper` only 4–5 turns went to the CPU and they
  were slow there, and Piper (also on the CPU) got slower; p95 got worse
  (5.2 s at 8, 9.2 s at 16). It stays off by default; see
  [decisions](docs/decisions.md).
- **The transport and VAD are not the limit**: with stub models the server
  answers 48 concurrent real-time sessions at p95 604 ms with 100%
  completion, and moving Silero VAD off the event loop changes nothing at
  that scale.
- **Accuracy on clean speech:** the full speech loop costs 0.8–2.4 chrF++
  against text-only MT on the same sentences (ASR WER 3.7–4.2%); the LLM
  judge, which weighs names and numbers, drops more (77.2 vs 83.1 on
  en-es).
- **Phone-quality audio is the weak spot:** 62% of sentences completed and
  WER 62%. Most of the loss is the VAD: Silero at 16 kHz misses much of the
  band-limited speech (checked by hand on a few sentences; the fix is next on
  the roadmap).
- **Glossary enforcement** lifts required-term adherence from 50–61% (NLLB
  alone) to 97.8–100%.

<!-- results:start -->
_Generated by `uv run rvt report` from `benchmarks/results/`. Method: [docs/benchmarks.md](docs/benchmarks.md)._

### Latency under load (end of speech → first translated audio)

**Default stack: Silero VAD, mlx-whisper small (GPU), NLLB-200 600M (MPS int8/fp16), Piper**: en→es, 4 turns per session, real-time audio, engines silero + mlx-whisper small + nllb-600M (mps) + piper

| Sessions | Turns | Completed | p50 | p95 | p99 | STT queue / compute (mean) | MT queue / compute (mean) | MT batch (mean) | Turns per STT engine |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 1 | 4 | 100.0% | 1,136.2 ms | 1,576.9 ms | 1,613.3 ms | 0.20 ms / 275.7 ms | 2.30 ms / 313.4 ms | 1.00 | mlx-whisper 4 |
| 4 | 16 | 100.0% | 1,465.6 ms | 1,899.5 ms | 1,948.0 ms | 0.00 ms / 417.1 ms | 38.8 ms / 467.8 ms | 1.00 | mlx-whisper 16 |
| 8 | 32 | 100.0% | 2,447.8 ms | 4,172.3 ms | 4,531.8 ms | 303.2 ms / 454.2 ms | 325.9 ms / 834.1 ms | 1.48 | mlx-whisper 32 |
| 16 | 64 | 100.0% | 5,442.8 ms | 7,001.5 ms | 7,949.5 ms | 1,311.9 ms / 567.4 ms | 819.4 ms / 1,660.0 ms | 3.00 | mlx-whisper 64 |

<sub>Source: `benchmarks/results/loadtest-default-stack.json` · commit `aadd9bc` · 2026-12-06T19:02:25Z<br>
Command: `rvt loadtest --sessions 1,4,8,16 --turns 4 --ramp-s 4 --cooldown-s 3 --workers 2 --name default-stack --title 'Default stack: Silero VAD, mlx-whisper small (GPU), NLLB-200 600M (MPS int8/fp16), Piper' --engines 'silero + mlx-whisper small + nllb-600M (mps) + piper'`<br>
Hardware: Apple M5, 16.0 GB, macOS 27.2.1; load avg 2.96 (1 min) at start, swap used 3.6 GB</sub>

**Same stack + STT spill-over to faster-whisper small on the CPU (RVT_STT_SPILLOVER=faster-whisper)**: en→es, 4 turns per session, real-time audio, engines silero + mlx-whisper small, overflow faster-whisper small int8 CPU + nllb-600M (mps) + piper

| Sessions | Turns | Completed | p50 | p95 | p99 | STT queue / compute (mean) | MT queue / compute (mean) | MT batch (mean) | Turns per STT engine |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 1 | 4 | 100.0% | 1,616.9 ms | 2,052.3 ms | 2,090.4 ms | 0.20 ms / 506.1 ms | 2.70 ms / 399.2 ms | 1.00 | mlx-whisper 4 |
| 4 | 16 | 100.0% | 1,340.8 ms | 2,211.6 ms | 2,517.6 ms | 0.40 ms / 269.9 ms | 2.50 ms / 286.7 ms | 1.00 | mlx-whisper 16 |
| 8 | 32 | 100.0% | 2,264.1 ms | 5,246.4 ms | 5,926.3 ms | 49.3 ms / 804.8 ms | 42.0 ms / 285.9 ms | 1.06 | mlx-whisper 28, faster-whisper 4 |
| 16 | 64 | 100.0% | 4,565.4 ms | 9,210.3 ms | 12,873.1 ms | 833.0 ms / 972.0 ms | 32.9 ms / 328.9 ms | 1.16 | mlx-whisper 59, faster-whisper 5 |

<sub>Source: `benchmarks/results/loadtest-stt-spillover.json` · commit `aadd9bc` · 2026-12-06T19:05:02Z<br>
Command: `rvt loadtest --sessions 1,4,8,16 --turns 4 --ramp-s 4 --cooldown-s 3 --workers 2 --name stt-spillover --title 'Same stack + STT spill-over to faster-whisper small on the CPU (RVT_STT_SPILLOVER=faster-whisper)' --engines 'silero + mlx-whisper small, overflow faster-whisper small int8 CPU + nllb-600M (mps) + piper'`<br>
Hardware: Apple M5, 16.0 GB, macOS 27.2.1; load avg 4.82 (1 min) at start, swap used 3.5 GB</sub>

**Transport + VAD only (stub models): VAD on the event loop**: en→es, 3 turns per session, real-time audio, engines stub STT/MT/TTS, Silero VAD

| Sessions | Turns | Completed | p50 | p95 | p99 | STT queue / compute (mean) | MT queue / compute (mean) | MT batch (mean) | Turns per STT engine |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 16 | 48 | 100.0% | 546.1 ms | 617.3 ms | 625.3 ms | 0.10 ms / 0.20 ms | 2.10 ms / 0.10 ms | 1.04 | – |
| 32 | 96 | 100.0% | 544.1 ms | 603.4 ms | 625.1 ms | 0.00 ms / 0.20 ms | 2.10 ms / 0.10 ms | 1.01 | – |
| 48 | 144 | 100.0% | 562.5 ms | 603.8 ms | 633.7 ms | 0.00 ms / 0.10 ms | 1.90 ms / 0.10 ms | 1.03 | – |

<sub>Source: `benchmarks/results/loadtest-vad-loop.json` · commit `bf6798b-dirty` · 2026-12-06T18:46:08Z<br>
Command: `rvt loadtest --url ws://127.0.0.1:8781/v1/stream --sessions 16,32,48 --turns 3 --ramp-s 3 --cooldown-s 3 --workers 4 --name vad-loop --title 'Transport + VAD only (stub models): VAD on the event loop' --engines 'stub STT/MT/TTS, Silero VAD'`<br>
Hardware: Apple M5, 16.0 GB, macOS 27.2.1; load avg 35.48 (1 min) at start, swap used 6.4 GB</sub>

**Transport + VAD only (stub models): VAD on a 4-thread pool**: en→es, 3 turns per session, real-time audio, engines stub STT/MT/TTS, Silero VAD

| Sessions | Turns | Completed | p50 | p95 | p99 | STT queue / compute (mean) | MT queue / compute (mean) | MT batch (mean) | Turns per STT engine |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 16 | 48 | 100.0% | 545.7 ms | 616.9 ms | 624.9 ms | 0.00 ms / 0.10 ms | 2.10 ms / 0.10 ms | 1.02 | – |
| 32 | 96 | 100.0% | 544.9 ms | 606.0 ms | 625.8 ms | 0.00 ms / 0.10 ms | 2.00 ms / 0.10 ms | 1.03 | – |
| 48 | 144 | 100.0% | 562.6 ms | 603.1 ms | 624.1 ms | 0.00 ms / 0.00 ms | 1.90 ms / 0.10 ms | 1.02 | – |

<sub>Source: `benchmarks/results/loadtest-vad-pool.json` · commit `bf6798b-dirty` · 2026-12-06T18:47:13Z<br>
Command: `rvt loadtest --url ws://127.0.0.1:8781/v1/stream --sessions 16,32,48 --turns 3 --ramp-s 3 --cooldown-s 3 --workers 4 --name vad-pool --title 'Transport + VAD only (stub models): VAD on a 4-thread pool' --engines 'stub STT/MT/TTS, Silero VAD'`<br>
Hardware: Apple M5, 16.0 GB, macOS 27.2.1; load avg 14.38 (1 min) at start, swap used 4.4 GB</sub>

### Accuracy through the full speech loop (FLORES-200 devtest)

| Pair | Audio | n | Completed | chrF++ speech / text-only | BLEU speech / text-only | ASR WER | LLM judge 0–100 speech / text-only |
|---|---|---:|---:|---:|---:|---:|---:|
| en-es | clean | 100 | 100.0% | 51.9 / 53.5 | 24.6 / 27.3 | 3.7% | 77.2 / 83.1 (n=50) |
| en-es | phone | 50 | 62.0% | 22.8 / 52.7 | 4.96 / 27.7 | 62.3% | – |
| en-es | clean, same 50 sentences | 50 | 100.0% | 51.1 | 24.6 | 3.6% | – |
| en-de | clean | 50 | 100.0% | 52.9 / 55.3 | 24.2 / 28.8 | 3.9% | – |
| en-hi | clean | 50 | 100.0% | 48.8 / 49.7 | 29.6 / 31.8 | 3.9% | – |
| es-en | clean | 50 | 100.0% | 53.7 / 55.9 | 25.2 / 28.4 | 4.2% | – |

Text-only: the same MT engine on the reference source text, same sentence ids. ASR WER: transcript vs source text.

Scale up (reuses cached rows and judgements): `rvt eval flores --name flores-devtest --pairs en-es,en-de,en-hi,es-en --n 150 --seed 0 --conditions clean,phone --phone-pairs en-es (no --scale / --judge-n: every pair at n=150, everything judged; sentences and judgements already done are reused from the cache)`

<sub>Source: `benchmarks/results/eval-flores-devtest.json` · commit `bf6798b-dirty` · 2026-12-06T18:50:29Z<br>
Command: `rvt eval flores --name flores-devtest --pairs en-es,en-de,en-hi,es-en --n 50 --scale "en-es:clean=100,en-es:phone=50" --seed 0 --conditions clean,phone --phone-pairs en-es --url ws://127.0.0.1:8790/v1/stream --sessions 8 --speed 2 --turn-timeout-s 300 --start-timeout-s 60 --judge --judge-n "en-es:clean=50" --judge-concurrency 2 --judge-max-calls 10 --judge-text-cached-only`<br>
Hardware: Apple M5, 16.0 GB, macOS 27.2.1; load avg 3.62 (1 min) at start, swap used 4.9 GB</sub>

### Glossary adherence

| Pair | Sentences | Terms | NLLB alone | Placeholders + inline retry | Inline retries |
|---|---:|---:|---:|---:|---:|
| en-es | 40 | 46 | 60.9% (28/46) | 100.0% (46/46) | 0 |
| en-de | 40 | 46 | 50.0% (23/46) | 100.0% (46/46) | 1 |
| en-hi | 40 | 46 | 60.9% (28/46) | 97.8% (45/46) | 4 |

<sub>Source: `benchmarks/results/glossary-glossary.json` · commit `bf6798b-dirty` · 2026-12-06T18:52:25Z<br>
Command: `rvt eval glossary --name glossary --targets es,de,hi --no-llm-repair`<br>
Hardware: Apple M5, 16.0 GB, macOS 27.2.1; load avg 6.52 (1 min) at start, swap used 4.7 GB</sub>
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
- [ ] Phone audio: VAD tuned for 8 kHz band-limited speech (62% completion today)
- [ ] More throughput per GPU: batched Whisper decoding, or STT and MT on separate devices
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
