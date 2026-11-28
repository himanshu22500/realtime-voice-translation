# Architecture

How the `rvt` server turns a stream of microphone audio into translated
speech, and why it is built the way it is. The wire protocol is in
[`protocol.md`](protocol.md), running and tuning it in
[`operations.md`](operations.md). Measured latencies are in the
[README results](../README.md#results); this document has no performance
numbers of its own.

## 1. Overview

The server is a **cascade**: voice-activity detection (VAD) decides when a
speaker has finished a turn, Whisper transcribes the turn, NLLB-200 translates
the text, and Piper (or macOS `say`) speaks the translation back over the same
WebSocket. A cascade can be measured stage by stage, lets the glossary be
enforced on plain text, and lets each stage use the best small local model for
its job; every stage sits behind a `Protocol`, so it can be swapped or stubbed.
An LLM (the headless Claude Code CLI by default) is used only off the
real-time path: for the handover summary, and optionally for glossary repair or
as a slow, quality-first translation engine. The reasoning behind these choices
is in the [README design decisions](../README.md#design-decisions) and
[`decisions.md`](decisions.md).

## 2. Components

```mermaid
flowchart LR
    C["Client<br/>PCM16 16 kHz in, PCM16 out"] <-->|"WebSocket /v1/stream"| WS

    subgraph Process["rvt process (one asyncio event loop)"]
        WS["Conversation<br/>receive loop"] --> RF["Reframer"] --> VAD["VAD<br/>speech_prob per frame"] --> EP["Endpointer"]
        EP -->|TurnEnd| Q[["per-session turn queue<br/>(bounded)"]]
        Q --> TW["turn worker"] --> P["Pipeline.run_turn"]
        P --> STT["STT pool<br/>(1 thread)"]
        P --> MTB["MTBatcher<br/>(all sessions)"] --> MT["MT pool"]
        P --> TTS["TTS pool<br/>(2 threads)"]
        P -.->|"glossary miss, opt-in"| LLM["LLM provider<br/>claude -p / Anthropic API"]
        WS -.->|handover| SUM["summary"] -.-> LLM
        TW --> STORE[("SessionStore<br/>memory / Redis")]
        P -.-> OBS["OTel spans<br/>Prometheus metrics<br/>JSON logs"]
    end
```

| Module | Responsibility |
|---|---|
| `server.py` | FastAPI app: auth, `/healthz`, `/readyz`, `/metrics`, `/v1/languages`, the `/v1/stream` WebSocket. `Conversation` (receive loop + turn worker per session), session open/resume, background engine loading, `drain()`. |
| `endpointing.py` | `Endpointer`: turns per-frame speech probabilities into `SpeechStart` / `TurnEnd` events; carries the turn's PCM and timestamps. |
| `pipeline.py` | `StageRunner` (thread pool per stage, queue vs compute timing), `MTBatcher` (continuous batching across sessions), glossary enforcement, `run_turn` (STT → MT → TTS → socket), spans and stage metrics. |
| `engines/base.py` | The `VAD`, `STT`, `Translator`, `TTS` protocols and the `Engines` bundle (with `warmup`). |
| `engines/vad.py`, `stt.py`, `mt.py`, `tts.py` | Silero v5 ONNX / WebRTC VAD; mlx-whisper / faster-whisper; NLLB-200 on CTranslate2, `LLMTranslator`; Piper, `say`, `AutoTTS`. |
| `engines/stub.py`, `factory.py` | Deterministic stubs (and the naive `EnergyVAD`) for offline tests and `rvt serve --stub`; building engines from settings. |
| `glossary.py` | Placeholder protect/restore, inline fallback, accent- and case-insensitive term check. |
| `text.py` | Sentence splitting (short fragments merged into the next sentence). |
| `llm.py` | `LLMProvider` protocol; locked-down `ClaudeCodeProvider`; optional `AnthropicAPIProvider`. |
| `summary.py` | Handover summary via the LLM, with retries and an extractive fallback. |
| `session.py` | `SessionState`, `TurnRecord`, memory and Redis stores. |
| `telemetry.py`, `logs.py` | Prometheus registry and metrics, tracer setup, event-loop lag watcher; JSON log formatter. |
| `client.py` | The WebSocket client used by the load test and eval; measures latency on its own clock. |
| `config.py` | `RVT_*` settings, validated at startup. |
| `cli.py` | `rvt serve` (uvicorn with drain-before-close on SIGTERM), load test, eval, benches. |

## 3. Lifecycle of a session

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server (receive loop)
    participant W as Turn worker
    participant P as Pipeline + pools
    participant R as SessionStore

    C->>S: WebSocket upgrade (API key in header or ?api_key=)
    alt key invalid
        S-->>C: closed before accept
    end
    S->>S: accept; ready and not draining? sessions < max?
    alt not ready / draining / full
        S-->>C: error + close 1013
    end
    C->>S: start {session_id?, langs?, glossary?} (or query params, or audio first)
    S->>R: load(session_id) then save(state)
    S-->>C: ready {session_id, langs, input_sample_rate, glossary}
    loop every binary message
        C->>S: PCM16 frames (silence included)
        S->>S: Reframer → VAD.speech_prob → Endpointer.push
        S-->>C: vad speech_start (after min_speech_ms)
        S-->>C: vad speech_end (after hangover_ms of silence)
        S->>W: put_nowait(TurnEnd) or turn_dropped "overloaded"
    end
    W->>P: run_turn (with a snapshot of the session config)
    P->>P: STT (stt pool)
    P-->>C: transcript
    P->>P: MT via MTBatcher (+ glossary)
    P-->>C: translation {glossary applied/missed/repaired}
    P->>P: TTS per sentence (tts pool)
    P-->>C: audio_start, binary PCM chunks…, audio_end
    P-->>C: turn_metrics {timings_ms}
    W->>R: append_turn + save(state)
    C->>S: handover
    S->>R: history(session_id)
    S-->>C: summary {text, source: llm | extractive}
    C->>S: close (or idle timeout / server drain → 1001)
```

State is written to the store at three points: when the session opens (before
`ready`), when a `config` or `glossary` message changes it, and after every
completed turn (the turn record is appended to the history and the state is
saved). Nothing about an in-progress turn (VAD state, buffered audio, queued
turns) is persisted.

Audio sent before `start` is not lost: if the first message is binary, it is
processed right after `ready`. A first text message that isn't `start` closes
the socket with 1008.

## 4. A turn's timeline

All server timestamps are `time.perf_counter()` (monotonic) on the server.
Two come from the endpointer, the rest from the pipeline:

```
 speech        last voiced     turn end      STT worker   MT batch    first TTS   first audio   last audio
 starts        frame arrives   decided       picks it up  done        sentence    byte sent     byte sent
   |---------------|--------------|-------------|------------|-----------|-----------|-------------|
                  eos         endpoint_at
                   <endpoint_delay>
                                  <session  ><stt_queue|stt><mt_queue|mt><tts_queue|tts_first>
                                   queue wait
                   <---------------------- eos_to_first_audio ----------------------->
                   <------------------------------------- total ------------------------------------>
```

| Field | Measured from → to | Where |
|---|---|---|
| `speech_ms` | voiced frames in the turn × frame length (stream time) | `Endpointer` |
| `endpoint_delay` | `speech_end_at` (wall-clock arrival of the message holding the last voiced frame) → `endpoint_at` (the frame that crossed `hangover_ms`, or the forced end) | `Endpointer._finish` |
| `stt_queue` / `stt` | submitted to the STT pool → a worker starts / worker start → transcript returned | `StageRunner.run` |
| `mt_queue` / `mt` | request put on the batcher → its batch starts computing (includes the batch window and any batch already running) / that batch's compute time. With a glossary retry both are summed over the two passes. | `MTBatcher._loop` |
| `tts_queue` / `tts_first` | first sentence submitted to the TTS pool → worker starts / synthesis of the **whole first sentence** | `run_turn` |
| `eos_to_first_audio` | `eos` → after the first binary audio chunk was handed to the socket | `run_turn` |
| `total` | `eos` → after `audio_end` was sent | `run_turn` |

Two things are deliberately not separate fields. The wait in the
**per-session turn queue** (behind earlier turns of the same session) is the
gap between `endpoint_at` and the start of the `stt` span; it is inside
`eos_to_first_audio` and `total` but not reported on its own. And `eos` is
taken when the receive loop *processes* the message, so event-loop lag (see
§6) delays it and hides from every server-side number.

**The client's number differs.** `client.py` takes `speech_end_sent` on its
own clock right after sending the 20 ms frame that holds the last speech
sample (found by its own energy-based `speech_bounds`, not by the server's
VAD), and `first_audio_at` when the first binary message of the utterance's
last turn arrives. It therefore adds the uplink, any buffering before the
receive loop runs, and the downlink, and its idea of "end of speech" can
differ from the VAD's by a frame or so. The client-measured number is the one
the README quotes; `turn_metrics` explains where the time went.

## 5. Turn-taking

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Candidate: prob ≥ threshold<br/>(pre-roll frames prepended)
    Idle --> Idle: prob < threshold<br/>(frame kept in pre-roll ring)
    Candidate --> Speaking: voiced ≥ min_speech_ms<br/>emit SpeechStart
    Candidate --> Idle: silence ≥ hangover_ms<br/>(click/cough dropped, tail kept as pre-roll)
    Speaking --> Speaking: prob ≥ threshold − 0.15 resets silence
    Speaking --> Idle: silence ≥ hangover_ms<br/>emit TurnEnd
    Speaking --> Idle: turn length ≥ max_turn_ms<br/>emit TurnEnd(forced)
    Speaking --> Idle: end_turn message<br/>emit TurnEnd(forced)
```

All lengths count frames, i.e. **stream time** (samples), not wall-clock, so
the endpointer behaves identically whether audio arrives in real time or
faster (the eval streams faster than real time). Wall-clock times are only
recorded for latency. The emitted audio is pre-roll + speech + `tail_ms`
(150 ms) of the trailing silence; the rest of the hangover is cut off so
Whisper isn't fed long silence.

| Knob (`RVT_…`) | Default | Lower | Higher |
|---|---|---|---|
| `VAD_THRESHOLD` (Silero only; WebRTC and energy use 0.5) | 0.5 | catches quiet speech, more false starts from noise | misses soft speech onsets |
| hysteresis (`threshold − 0.15`, floor 0.05, fixed) | | once a turn is confirmed, dips in probability mid-word don't count as silence | |
| `MIN_SPEECH_MS` | 250 | short words ("yes") become turns, so do coughs | coughs and clicks ignored, very short replies too |
| `HANGOVER_MS` | 500 | lower latency, every ms saved directly; pauses mid-sentence cut the speaker off | fewer cut-offs, every ms added to every turn |
| `PRE_ROLL_MS` | 200 | less audio before the trigger; soft first syllables get clipped | more context for Whisper, slightly longer decode |
| `MAX_TURN_MS` | 15000 | monologues split into more turns, each translated sooner | longer turns, longer decodes, more audio waiting |
| `end_turn` (push-to-talk) | | ends the turn with no hangover at all; the client decides | |

The hangover is the single biggest fixed cost in the latency budget, which is
why `endpoint_delay` is reported separately: if it dominates, the fix is
turn-taking, not models.

## 6. Concurrency model

**The event loop** (one per process) runs every session's receive loop, the
reframer, **VAD inference inline per frame**, the endpointer, control
messages, all socket sends, every turn worker's orchestration, the MT batcher
loop, the handover tasks, LLM subprocess I/O (`asyncio` subprocess, so it
doesn't block), the async Redis client, and a watcher that records how late a
50 ms timer fires (`rvt_event_loop_lag_seconds`).

Running VAD on the loop is a deliberate trade: Silero is a tiny ONNX model
pinned to one intra-op thread (WebRTC VAD is cheaper still), and calling it
inline avoids a thread hop per frame. The cost is that the loop's per-frame
work grows with the session count; if it saturates a core, *every* session's
audio handling, `eos` timestamps and sends stall together. The lag histogram
exists to catch exactly that.

**Model calls** are blocking and run on one `ThreadPoolExecutor` per stage
(`StageRunner`). Each call records the time from submission to a worker
picking it up (`queue`) separately from the call itself (`compute`).

- **STT: one worker by default.** MLX evaluation is not safe from several
  threads, so `MlxWhisperSTT` serializes on a lock anyway; more workers would
  only move the queue from the executor to the lock and hide it from the
  `queue` metric. faster-whisper can take parallel calls, each with its own CPU
  threads.
- **MT: continuous batching across sessions.** `MTBatcher` runs one batch at a
  time. The first waiting request starts a batch; the batcher then takes
  whatever else is already queued, waits up to a 2 ms window for more, and
  stops at `RVT_MT_MAX_BATCH` sentences (a single request's sentences are never
  split, so a batch can slightly exceed it). While that batch computes, requests
  from every session pile up and form the next one. NLLB takes mixed language
  pairs in one batch (each sentence carries its own source and target token).
  Because the batcher awaits each batch before forming the next, only one MT
  batch is ever in flight, whatever `RVT_MT_WORKERS` says.
- **TTS: two workers by default**, so two sessions can synthesize at once.
  Within a turn, sentences are synthesized one after another; each sentence's
  audio is collected, then sent in 100 ms chunks.

The NLLB device is chosen at load time: on Apple Silicon CTranslate2's MPS
backend with `int8_float16` (int8 weights, float16 compute), elsewhere CPU
`int8`.

**Ordering.** Each session has exactly one turn worker reading a FIFO queue,
so turns are answered strictly in order, one at a time. Within a turn the
events are `transcript` → `translation` → `audio_start` → binary chunks →
`audio_end` → `turn_metrics` (or `turn_dropped` instead). A single send lock
per session serializes writes from the receive loop, the turn worker and the
handover task, so JSON events such as the next turn's `vad` may appear between
audio chunks; clients attribute binary messages to the most recent
`audio_start`. The worker snapshots the session's config when it dequeues a
turn, so a `config` change applies to every turn not yet started.

**Backpressure and limits.**

| Mechanism | Setting | What happens |
|---|---|---|
| Per-session turn queue | `MAX_QUEUED_TURNS` (3) | A finished turn that doesn't fit is shed at once: `turn_dropped` `overloaded`, `rvt_turns_total{outcome="shed"}`. Latency can't grow without bound. |
| Per-turn timeout | `TURN_TIMEOUT_S` (30) | Covers `run_turn` only (not the session queue). On expiry: `turn_dropped` `timeout`. |
| Session cap | `MAX_SESSIONS` (64) | New sockets get `error` "server full" and 1013. |
| Idle timeout | `IDLE_TIMEOUT_S` (60) | No message at all: `error` "idle timeout", close 1001. |
| Message size | `MAX_MESSAGE_BYTES` | Passed to uvicorn as `ws_max_size`; the app also rejects larger audio messages with an `error`. |

There is no global queue bound beyond `MAX_SESSIONS × (1 + MAX_QUEUED_TURNS)`
turns; the executor queues in front of each stage are unbounded, which is
what makes their `queue` time a faithful bottleneck signal.

**Draining.** `drain()` marks the server draining (`/readyz` → 503, new
sockets → 1013, newly ended turns → `turn_dropped` `draining`), waits up to
`SHUTDOWN_GRACE_S` for every session to finish its queued and running turns,
then closes the rest with 1001. Uvicorn closes WebSockets itself on shutdown
*before* the ASGI lifespan shutdown runs, so a drain in the lifespan alone
would come too late; `rvt serve` therefore overrides uvicorn's signal handler
to run `drain()` first on SIGTERM/SIGINT (a second signal exits at once). The
lifespan runs it again as a no-op, then shuts the stage pools down. Speech that
hasn't reached a turn end when the drain starts is lost.

**Known costs and risks.**

- VAD on the event loop: CPU contention shows up as loop lag for all sessions.
- A timed-out or cancelled turn cancels the *await*, not the thread: the model
  call keeps running to completion on its worker, so a hung STT call keeps the
  single STT worker busy and later turns queue behind it.
- A turn that fails or times out after `audio_start` leaves partial audio with
  no `audio_end`; `turn_dropped` closes it.
- Each process holds one copy of every model; scale with processes per GPU or
  host, not threads (see [operations](operations.md#scaling-out)).

## 7. Glossary enforcement

Glossaries are stored per language pair (`"en-es" → {term: translation}`) and
the turn uses the one for its pair. NLLB has no constrained decoding, so the
pipeline enforces terms around it:

1. **Placeholders.** `protect()` replaces each source term (whole word,
   case-insensitive, longest first so "purchase order" beats "order") with
   `[T0]`, `[T1]`… NLLB copies bracketed tokens through; `restore()` puts the
   required target term back, tolerating spacing and case changes in the
   placeholder.
2. **Inline retry.** If any sentence with terms still contains a placeholder
   or lacks a required term, that sentence is translated again with the
   target terms written directly into the source (`inline()`), in a second
   batched MT call.
3. **LLM repair (opt-in, `RVT_GLOSSARY_LLM_REPAIR`).** Sentences still missing
   a term are sent one by one to the LLM with the source, the draft and the
   relevant glossary entries, asking (JSON schema) for a minimal fix. An
   `LLMError` leaves the draft as it was.
4. **Check.** Every glossary term found in a source sentence is checked in its
   translation (case- and accent-insensitive substring), giving `applied`,
   `missed` and `repaired` lists in the `translation` event and
   `rvt_glossary_terms_total{result}`.

The check is literal: an inflected form of the required term counts as a
miss. Engines with `native_glossary = True` (the LLM translator) get the
glossary inside each `MTRequest` and skip steps 1–3; the check still runs.
Same-language pairs skip translation entirely.

## 8. The LLM's role

The LLM is never needed for a turn to complete.

| Use | When | On the turn's path? | If it fails |
|---|---|---|---|
| Handover summary | client sends `handover` | No: a background task; the session keeps streaming | Retried `RVT_LLM_RETRIES` times with exponential backoff and jitter, then an extractive summary (turn count, pairs, first and last utterance); `source: "extractive"` |
| Glossary repair | opt-in, only on a remaining miss | Yes, for that turn only (adds seconds) | Draft kept, term reported as `missed` |
| `LLMTranslator` (`RVT_MT_ENGINE=llm`) | chosen explicitly | Yes; it's the quality path, not the real-time one | The turn fails (`turn_dropped` with the error); a wrong number of translations is an error too |

`LLMTranslator` runs on an MT worker thread, so each call gets its own event
loop (`asyncio.run`). It still goes through the batcher, so concurrent
sessions share one prompt.

**Providers.** `claude-code:<model>` (default) runs `claude -p`, using the
CLI's existing sign-in; `anthropic:<model>` calls the Messages API over plain
HTTP and only works with `ANTHROPIC_API_KEY`. Fable models are rejected by the
settings validator and by both providers. If the provider can't be built at
startup the server logs `no LLM provider` and runs without one (extractive
summaries, no repair).

**Lockdown of `claude -p`.** Prompts contain what callers said, so every call
runs with: `--tools ""` (no tools), `--strict-mcp-config` with no config (no
MCP servers), `--settings {"disableAllHooks": true}`,
`--no-session-persistence`, the task's own `--system-prompt`,
`--output-format json` and `--json-schema` when structured output is wanted.
The prompt is passed on stdin from a temporary file (never on the command
line), the working directory is a fresh empty temp directory, and
`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` and the parent Claude Code session
variables are removed from the environment. A call past `RVT_LLM_TIMEOUT_S` is
killed. Any non-success result, missing JSON or missing structured output
raises `LLMError`.

## 9. State

| In `SessionState` | Notes |
|---|---|
| `id` | client-chosen (trimmed to 64 chars) or 12 random hex chars |
| `source_lang`, `target_lang` | current pair; `config` changes it live |
| `glossaries` | per pair, at most 500 terms per `glossary` message |
| `created_at`, `turns` | `turns` counts completed turns |

The conversation history is separate: a list of `TurnRecord`s (turn number,
pair, source text, target text, time), used only by the handover summary.

| Store | Keys | Lifetime |
|---|---|---|
| `MemorySessionStore` (default) | Python dicts in the process | Until the process exits; never evicted |
| `RedisSessionStore` (`RVT_REDIS_URL`) | `rvt:session:<id>` (state JSON), `rvt:history:<id>` (list of record JSON) | Each expires `RVT_SESSION_TTL_S` after its last write |

**Resume.** A client that reconnects with the same `session_id` gets its pair,
glossaries and history back; with Redis that works on any instance and after
a restart, and the handover summary covers the whole conversation. An unknown
`session_id` creates a new session with that id. The endpointer's turn counter
starts at 1 again on every connection, so history can hold repeated turn
numbers across reconnects. Two simultaneous connections with one id both
write; the last write wins.

**If Redis is down.** Opening a session loads and saves state before `ready`,
so new sessions fail. On open sessions a failed write after a turn is logged
and counted (`rvt_store_errors_total`) and the conversation continues; a
failed write on `config` / `glossary` returns `error` "session store
unavailable" while the change still applies in memory; a handover can't read
the history. `/readyz` pings the store and reports `store` in its body but
stays 200 on store failure.

## 10. Observability

**Spans** (OpenTelemetry, service `realtime-voice-translation`, exporter
`none` / `console` / `otlp`):

| Span | Covers | Attributes / events |
|---|---|---|
| `turn` | `eos` → end of turn | `rvt.session_id`, `rvt.turn`, `rvt.source_lang`, `rvt.target_lang`, `rvt.speech_ms`, `rvt.outcome`, `rvt.eos_to_first_audio_ms` |
| `vad.endpoint` | `eos` → turn end decided (back-dated from perf-counter times) | `rvt.forced` |
| `stt` | queue + decode | `rvt.queue_ms`, `rvt.chars` |
| `mt` | queue + batch + glossary steps | `rvt.queue_ms`, `rvt.batch_size`, `rvt.sentences`, `rvt.glossary_missed` |
| `tts` | all sentences, including sends | event `first_audio_byte` |
| `handover.summary` | one summary | |

**Metrics** (`/metrics`, a per-app Prometheus registry): `rvt_sessions_active`,
`rvt_turns_total{outcome}` (`completed`, `dropped`, `shed`, `timeout`,
`failed`, `rejected_session`), `rvt_stage_seconds{stage,phase}`,
`rvt_eos_to_first_audio_seconds`, `rvt_endpoint_delay_seconds`,
`rvt_turn_total_seconds`, `rvt_mt_batch_size`,
`rvt_glossary_terms_total{result}`, `rvt_store_errors_total`,
`rvt_event_loop_lag_seconds`.

**Logs** are one JSON object per line on stderr: `ts`, `level`, `logger`,
`msg`, plus context such as `session_id`, `turn`, `pair`, `timings_ms` and
`exc`. `turn completed` carries the full per-stage timings.

**Finding the bottleneck.** Read `rvt_stage_seconds` by stage and phase:

- `queue` growing on one stage while its `compute` is flat: that stage is
  saturated. Faster hardware, a smaller model, parallel workers if the engine
  supports them, or fewer sessions per process.
- `compute` high with an empty queue: the model is slow on this hardware.
- `mt` `queue` up but `rvt_mt_batch_size` also up: batching is absorbing load,
  as designed; it's a problem only when the batch size hits the cap.
- `rvt_endpoint_delay_seconds` dominating: the hangover, not the models.
- `eos_to_first_audio` well above the sum of the stage times: turns waiting in
  the per-session queue (a session speaking faster than it's served).
- `rvt_event_loop_lag_seconds` up: something blocks the loop (VAD under CPU
  pressure is the usual suspect); all server-side timings are then optimistic.

## 11. Failure modes

| Component fails | What the client sees | What the operator sees |
|---|---|---|
| Engines still loading | `error` "server warming up", close 1013 | `/readyz` 503, `ready: false` |
| Engine load fails | same, until restart | `/readyz` 503 with `error`; log `engine startup failed` |
| Bad API key | handshake rejected | nothing per request (the warning at startup if keys are empty) |
| Session cap reached | `error` "server full", close 1013 | `rvt_turns_total{outcome="rejected_session"}` |
| Session queue full | `turn_dropped` `overloaded` | `outcome="shed"`, log `turn shed` |
| Whisper hears nothing | `turn_dropped` "no speech recognised" | `outcome="dropped"` |
| STT / MT / TTS raises | `turn_dropped` "error: …" (possibly after partial audio) | `outcome="failed"`, log `turn failed` with traceback |
| Turn too slow | `turn_dropped` `timeout` | `outcome="timeout"`, log `turn timed out`; the stage's `queue` time rising |
| Glossary term lost | `translation.glossary.missed` lists it | `rvt_glossary_terms_total{result="missed"}` |
| LLM unavailable | `summary` with `source: "extractive"`; repair skipped; with `MT_ENGINE=llm` turns fail | log `LLM summary failed; using extractive` or `no LLM provider` |
| Redis down | new sessions fail before `ready`; on open sessions `error` "session store unavailable" on config/glossary, no summary on handover | `rvt_store_errors_total`, Redis errors in logs, `/readyz` body `store: unavailable` (still 200) |
| Event loop blocked | every session's events and audio arrive late together | `rvt_event_loop_lag_seconds` |
| Client silent too long | `error` "idle timeout", close 1001 | log `session closed` |
| Client disconnects mid-turn | n/a | worker cancelled, sends suppressed, log `session closed` |
| Shutdown (`rvt serve`) | queued turns finish, new turns `turn_dropped` `draining`, then close 1001 | `/readyz` 503 `draining: true`, `rvt_sessions_active` falling |
