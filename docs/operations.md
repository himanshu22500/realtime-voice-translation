# Operations

How to run, configure, observe and scale the `rvt` server. The wire protocol
is in [`protocol.md`](protocol.md); adding engines and languages is in
[`extending.md`](extending.md).

## Running

### Locally with uv

```bash
uv sync --extra models            # add `--extra mlx` on Apple Silicon
uv run rvt serve                  # http://127.0.0.1:8780, WebSocket /v1/stream
uv run rvt serve --stub           # stub engines: no models, for wiring checks
```

Defaults are tuned for Apple Silicon: `mlx` Whisper, NLLB-200 on the GPU (MPS),
and Piper, falling back to macOS `say` (`RVT_TTS_ENGINE=auto`). On Linux set
`RVT_STT_ENGINE=faster-whisper` and `RVT_TTS_ENGINE=piper`.

### Docker

```bash
docker build -t rvt .
docker run --rm -p 8780:8780 -v rvt-data:/data -e RVT_API_KEYS=change-me rvt
```

The image (`Dockerfile`) is a two-stage build: `uv sync --frozen --no-dev
--extra models` in a builder, then only the virtualenv copied onto
`python:3.12-slim`. It runs as the non-root user `rvt` (uid 10001), binds
`0.0.0.0:8780`, and defaults to the CPU engines:

| Setting | Image default |
|---|---|
| `RVT_STT_ENGINE` | `faster-whisper` (int8, CPU) |
| `RVT_MT_ENGINE` | `nllb` (CTranslate2, int8 on CPU) |
| `RVT_TTS_ENGINE` | `piper` |
| `RVT_VAD_ENGINE` | `silero` |
| `HF_HOME` | `/data/hf` |
| `RVT_MODELS_DIR` | `/data/models` |

If you bind-mount a host directory on `/data` instead of a named volume, make
it writable by uid 10001.

### docker compose

```bash
cp .env.example .env              # set RVT_API_KEYS at least
docker compose up --build
```

Starts `rvt`, `redis` (session store, `RVT_REDIS_URL=redis://redis:6379/0`)
and `prometheus` on <http://localhost:9090>, scraping `rvt:8780/metrics` with
the example alert rules from `deploy/alerts.yml`. Compose pins the host,
port, model paths and Redis URL for the container; everything else comes from
the image defaults and `.env`.

## Configuration

Every setting is an environment variable with the prefix `RVT_`, also read
from `.env` in the working directory. [`.env.example`](../.env.example) lists
all of them with their defaults; `src/rvt/config.py` is the source of truth.
Values are validated at startup, so a bad value (an unknown language, an
out-of-range number, `min_speech_ms >= max_turn_ms`) stops the server with a
clear error instead of failing on the first call.

## Models: downloads and caching

Nothing is baked into the image. Models download on first start, while the
server is already live but not ready:

| What | Where it goes |
|---|---|
| Whisper (faster-whisper / mlx-whisper), NLLB-200 (`RVT_MT_MODEL`), Piper voices (`rhasspy/piper-voices`) | Hugging Face cache, `HF_HOME` |
| Silero VAD ONNX (from GitHub) | `RVT_MODELS_DIR/silero_vad.onnx` |

Keep both on a persistent volume (`/data` in the image) so restarts don't
download again. To pre-fetch, start the server once and wait for `/readyz` to
return 200. For an air-gapped host, fill `HF_HOME` and `RVT_MODELS_DIR` on a
connected machine, copy them over and set `HF_HUB_OFFLINE=1`.

Startup loads the engines in a background thread and then runs one warm-up
turn through every stage (VAD, STT, MT, TTS) for the default language pair.
Piper voices for other languages load on their first use.

Licences: Whisper is MIT, Silero VAD is MIT, NLLB-200 weights are
CC-BY-NC-4.0 (non-commercial), Piper voices vary per voice (see each voice's
model card).

## Auth and CORS

- `RVT_API_KEYS`: comma-separated keys. Empty means **no auth**; the server
  logs a warning at startup. Set it anywhere the port is reachable from a
  network. Clients send `Authorization: Bearer <key>`, `X-API-Key: <key>` or
  `?api_key=<key>` (browsers can't set headers on a WebSocket). Keys are
  compared in constant time. A rejected WebSocket is accepted and then closed
  with code 1008 (so browsers see the reason); a rejected HTTP call gets 401.
- Protected: `/v1/stream`, `/v1/languages`, and `/metrics` when
  `RVT_METRICS_PUBLIC=false`. `/healthz`, `/readyz` and the web client at `/`
  are always open.
- Query-string keys can end up in proxy access logs; prefer headers for
  non-browser clients, and terminate TLS in front of the server (`wss://`).
- `RVT_CORS_ORIGINS`: comma-separated origins (or `*`) allowed to call the
  HTTP endpoints from a browser on another origin. Empty means same-origin
  only. CORS does not apply to WebSockets; API keys are what protects
  `/v1/stream`.

## Health and readiness

| Endpoint | Meaning |
|---|---|
| `GET /healthz` | Liveness. 200 `{"status": "ok", "version": ...}` as soon as the process serves HTTP, including while models load. Use it for restarts (the Docker `HEALTHCHECK` uses it). |
| `GET /readyz` | Readiness. 200 only when the engines are loaded and warmed up and the server is not draining; otherwise 503. The body has `ready`, `draining`, `sessions`, `max_sessions`, the engine names, `store` (`ok` or `unavailable: …`, from a 2 s ping) and `error` if engine startup failed. Route traffic on it. |

A server whose engine startup failed stays live with `/readyz` at 503 and the
exception in `error`; fix the cause and restart it. A store (Redis) outage
shows in `/readyz`'s `store` field but doesn't make the server unready:
sessions keep working without it (see Troubleshooting).

A WebSocket opened while the server is not ready, or while it's draining, gets
an `error` event and close code 1013 (try again later).

## Graceful shutdown

`rvt serve` handles the first SIGTERM/SIGINT itself, before uvicorn closes
any connection:

1. The server goes into draining: `/readyz` → 503, new WebSockets get close
   code 1013, and a turn that ends now is answered with
   `turn_dropped: draining`.
2. Turns already queued or running finish and their audio is delivered, for
   up to `RVT_SHUTDOWN_GRACE_S` (default 10 s).
3. Every session is closed with 1001 (going away), then uvicorn shuts down
   and the model thread pools stop.

A second signal exits immediately. (Running the app under a bare `uvicorn`
command skips step 1–2: uvicorn closes WebSockets with 1012 at once and a
turn mid-pipeline is lost. Use `rvt serve`.)

For rollouts, also stop routing new sessions to the instance at the load
balancer first. Give the orchestrator more time than
`RVT_SHUTDOWN_GRACE_S` plus a few seconds before it kills the process
(compose uses `stop_grace_period: 20s`; on Kubernetes set
`terminationGracePeriodSeconds`). Clients should reconnect on 1001/1013 with
their `session_id`; with Redis they resume on any instance (see below).

## Capacity and backpressure

| Setting | Default | Effect |
|---|---|---|
| `RVT_MAX_SESSIONS` | 64 | Open sessions per process. More are refused with 1013 and counted as `rvt_turns_total{outcome="rejected_session"}`. |
| `RVT_MAX_QUEUED_TURNS` | 3 | Finished turns waiting per session. Beyond it new turns are shed (`turn_dropped`, reason `overloaded`), so latency can't grow without limit. |
| `RVT_TURN_TIMEOUT_S` | 30 | One turn through STT → MT → TTS; past it the turn is dropped (reason `timeout`). |
| `RVT_IDLE_TIMEOUT_S` | 60 | No message from the client: the session is closed. Clients should stream silence or send `ping`. |
| `RVT_MAX_MESSAGE_BYTES` | 65536 | Largest WebSocket message. |
| `RVT_STT_WORKERS`, `RVT_MT_WORKERS`, `RVT_TTS_WORKERS` | 1, 1, 2 | Threads per stage. All sessions in a process share one model per stage. `mlx` Whisper serializes on a lock, so more STT workers only help faster-whisper. MT runs one batch at a time by design (continuous batching across sessions), so `RVT_MT_WORKERS` > 1 doesn't add parallelism; raise `RVT_MT_MAX_BATCH` instead. |
| `RVT_MT_MAX_BATCH` | 16 | Translation is batched across sessions; the batch size is `rvt_mt_batch_size`. |
| `RVT_STT_SPILLOVER` | `none` | `faster-whisper`: a turn that finds the primary STT busy decodes on faster-whisper on the CPU (`RVT_STT_SPILLOVER_THREADS`, default 4); the STT stage gets ≥ 2 workers; `rvt_stt_turns_total{engine}` shows the split. Measured slower on a busy 10-core laptop (see `docs/decisions.md`); try it only with idle CPU cores. |

`RVT_MAX_SESSIONS` is a ceiling, not a capacity: the real limit is how many
turns per second the models finish. Find it with the load test, then set the
session limit below the point where p95 latency breaks your budget. On the
development machine (Apple M5, 16 GB, default stack) that point is about 4
sessions per process for p95 under 2 s (`loadtest-default-stack.json`);
past it, STT queueing and GPU sharing between Whisper and NLLB dominate.

### Scaling out

- **One model process per GPU or host.** Each process loads its own copy of
  every model and serializes inference on it. Running several processes on
  one GPU multiplies memory and contends for the same device. Scale up by
  giving each process its own GPU, or each host one process.
- **Horizontally:** run several instances behind a load balancer that
  supports WebSockets (HTTP/1.1 upgrade, idle timeout above
  `RVT_IDLE_TIMEOUT_S`), route on `/readyz`, and set `RVT_REDIS_URL` on all of
  them. A WebSocket stays on the instance that accepted it for its whole life;
  session state (language pair, glossaries, history) lives in Redis
  (`rvt:session:<id>`, `rvt:history:<id>`, expiring after
  `RVT_SESSION_TTL_S`), so a client that reconnects with the same
  `session_id` resumes on any instance and the handover summary covers the
  whole conversation. Without Redis, state is in process memory: use sticky
  routing on `session_id` and accept that a restart loses sessions.

## Metrics

`GET /metrics` serves Prometheus text format:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `rvt_sessions_active` | gauge | | Open WebSocket sessions |
| `rvt_turns_total` | counter | `outcome`: `completed`, `dropped` (nothing recognised), `shed`, `timeout`, `failed`, `rejected_session` | Turns by outcome |
| `rvt_stage_seconds` | histogram | `stage` (`stt`, `mt`, `tts`), `phase` (`queue`, `compute`) | Time per stage, queue wait split from compute |
| `rvt_eos_to_first_audio_seconds` | histogram | | Last speech frame received → first translated audio byte sent |
| `rvt_endpoint_delay_seconds` | histogram | | Last speech frame → turn end decided (VAD hangover) |
| `rvt_turn_total_seconds` | histogram | | Last speech frame → last audio byte sent |
| `rvt_mt_batch_size` | histogram | | Sentences per translation batch |
| `rvt_glossary_terms_total` | counter | `result` (`applied`, `missed`) | Glossary terms seen in source text |
| `rvt_event_loop_lag_seconds` | histogram | | How late a 50 ms timer fires on the event loop |
| `rvt_store_errors_total` | counter | | Session store (Redis) operations that failed |

Server-side latency starts when the last speech frame *arrives*; the client
also pays the network on both legs, so the client-measured number (load test)
is the one to quote.

### Example alerts

[`deploy/alerts.yml`](../deploy/alerts.yml) has these as Prometheus rules:

```yaml
# p95 end of speech → first audio above 2.5 s for 10 minutes
histogram_quantile(0.95,
  sum by (le) (rate(rvt_eos_to_first_audio_seconds_bucket[5m]))) > 2.5

# more than 1% of turns shed, timed out or failed
sum(rate(rvt_turns_total{outcome=~"shed|timeout|failed"}[5m]))
  / clamp_min(sum(rate(rvt_turns_total{outcome!="rejected_session"}[5m])), 1e-9)
  > 0.01

# sessions being refused at RVT_MAX_SESSIONS
sum(rate(rvt_turns_total{outcome="rejected_session"}[5m])) > 0

# p99 event-loop lag above 100 ms: something blocks the loop
histogram_quantile(0.99,
  sum by (le) (rate(rvt_event_loop_lag_seconds_bucket[5m]))) > 0.1
```

## Tracing

`RVT_OTEL_EXPORTER` = `none` (default), `console` (spans printed to stdout) or
`otlp`. Each turn is a `turn` span (session id, turn number, language pair,
speech length) with child spans `vad.endpoint`, `stt`, `mt` and `tts`; a
handover is a `handover.summary` span. The service name is
`realtime-voice-translation`.

`otlp` uses the OTLP/HTTP exporter, which is not installed by default:

```bash
uv add opentelemetry-exporter-otlp       # or opentelemetry-exporter-otlp-proto-http
export RVT_OTEL_EXPORTER=otlp
export OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318
```

For the Docker image, add the package to the project and rebuild. Without it
the server exits at startup with an `ImportError` (the tracer is built when
the app is created).

## Logs

`RVT_LOG_FORMAT=json` (default) writes one JSON object per line to stderr:
`ts` (UTC), `level`, `logger`, `msg`, plus context fields such as
`session_id`, `turn`, `pair`, `timings_ms` and `exc` (tracebacks). Uvicorn's
logs go through the same handler. `RVT_LOG_FORMAT=text` is for humans.
`RVT_LOG_LEVEL` sets the level; `httpx`, `huggingface_hub` and `piper` are
kept at WARNING.

Useful messages: `engines ready`, `engine startup failed`, `session opened` /
`session closed`, `turn completed` (with per-stage `timings_ms`), `turn shed`,
`turn timed out`, `turn failed`, `no LLM provider`.

## Troubleshooting

**No audio comes back.** Check the events: `transcript` but no `translation`
points at MT; `translation` but no `audio_start` at TTS; `turn_dropped` gives
the reason. Make sure the client sends PCM16 mono at **16 kHz** and plays
output at the `sample_rate` in `audio_start` (22050 Hz for Piper). In a
container, `RVT_TTS_ENGINE=auto` or `say` can't work (`say` is macOS-only):
use `piper`. If no `vad` events arrive at all, the audio is silent, too quiet,
or not 16 kHz PCM16.

**Turns are cut off mid-sentence.** The speaker's pause was longer than
`RVT_HANGOVER_MS` (500 ms). Raise it (700–900 ms suits slow speakers and
phone audio) at the cost of that much latency per turn, or let the client end
turns explicitly with `end_turn` (push-to-talk). Long monologues are also cut
at `RVT_MAX_TURN_MS`. Coughs and clicks shorter than `RVT_MIN_SPEECH_MS` are
ignored by design. With `silero`, lower `RVT_VAD_THRESHOLD` if quiet speech
is missed.

**High latency.** Look at `rvt_stage_seconds` by `stage` and `phase`. A
growing `queue` phase on one stage means that stage is the bottleneck: give it
faster hardware or a smaller model (`RVT_STT_MODEL=base`), more workers if the
engine is parallel, or fewer sessions per process. A large `compute` with an
empty queue means the model itself is slow on this hardware (CPU int8 Whisper
is much slower than MLX Whisper on Apple Silicon). High
`rvt_endpoint_delay_seconds` is the hangover, not the models. High
`rvt_event_loop_lag_seconds` means something blocks the event loop; VAD runs
on the loop, so check `RVT_VAD_ENGINE` and CPU saturation.

**Models fail to load.** `/readyz` returns 503 with `error`, and the log has
`engine startup failed` with the traceback. Usual causes: no network on first
start (pre-fill the caches), `/data` not writable by uid 10001, `mlx` engine
on a non-Apple machine (`ModuleNotFoundError: mlx_whisper`), or the models
extra not installed (`uv sync --extra models`). Out-of-memory kills during
startup show up as container restarts with no Python traceback; give the
container more memory or pick a smaller `RVT_STT_MODEL`.

**Redis is down.** Translation keeps working; what's lost is persistence.
New sessions start fresh in memory (a `session_id` can't be resumed), store
writes after each turn and on `config`/`glossary` fail and are counted in
`rvt_store_errors_total` (a `config`/`glossary` change still applies, and the
client gets an `error` "session store unavailable"), and a handover
summarises only the current connection's turns. `/readyz` shows
`"store": "unavailable: …"` but stays 200. Alert on
`rate(rvt_store_errors_total[5m]) > 0`. Restore Redis; clients that
reconnect afterwards get persistence back.
