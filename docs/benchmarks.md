# Benchmarks: method and how to reproduce

Three scripts produce every number in the README. Each writes one JSON file
to `benchmarks/results/` holding the measurements plus where they were taken:
hardware, OS, Python and library versions, git commit, settings, and the
machine's load average, swap use and free memory when the run started (and
ended). `uv run rvt report` regenerates the README tables from those files.

| Script | Measures | Result file |
|---|---|---|
| `rvt loadtest` | end of speech → first translated audio, under N concurrent real-time sessions; completion rate; per-stage queue vs compute | `loadtest-<name>.json` |
| `rvt bench stages` | each engine alone, in-process: STT per utterance, MT per batch size, TTS first chunk | `stages-<name>.json` |
| `rvt eval flores` / `rvt eval glossary` | translation quality through the full speech loop; glossary adherence | `eval-<name>.json`, `glossary-<name>.json` |

All three take a `--seed` (or are deterministic) and parameters to scale up
later; nothing is hard-wired to the sizes used so far.

## Setup (once)

```bash
uv sync --extra models --extra mlx --extra eval   # Apple Silicon
uv run rvt loadtest-audio                         # 20 clips → data/loadtest/en
uv run rvt serve                                  # in another terminal; wait for /readyz
```

## Load test

```bash
# the README's run (server started with `rvt serve`, default settings):
uv run rvt loadtest --sessions 1,4,8,16 --turns 4 --ramp-s 4 --cooldown-s 3 \
  --workers 2 --name default-stack
# bigger: more levels, longer sessions, several generator processes
uv run rvt loadtest --sessions 1,2,4,8,16,24,32 --turns 10 --seed 0 \
  --workers 4 --name sweep --title "Default stack"
```

**What a session does.** It opens a WebSocket, sends `start`, then streams
20 ms PCM16 frames *at real-time pace*, exactly like a microphone: the
utterance, then silence until the server has answered every turn it heard,
then a seeded 0.5–1.5 s pause, then the next utterance. Sessions start at
seeded random offsets within `--ramp-s` so they don't speak in lockstep.
Utterances are drawn (seeded) from 20 author-written customer-service and
medical sentences (`src/rvt/data/loadtest_en.txt`), rendered with macOS
`say` (a different synthesiser from the server's Piper voices), 2–5 s each.

**Latency** is measured on the client's clock: from sending the frame that
contains the last speech sample of an utterance (found by an energy
threshold on the clip) to receiving the first binary audio message for it.
This includes the VAD hangover (the server must hear `RVT_HANGOVER_MS` of
silence before it knows the turn is over), queueing, all three models and
the network. Reported: p50, p90, p95, p99, mean, max.

**Completion rate**: utterances that got translated audio back, over
utterances sent. A turn shed by backpressure, timed out, or dropped because
nothing was recognised counts as not completed (reasons are listed in the
result file).

**The profile.** Every server turn reports its stage timings
(`turn_metrics`), with queue wait (time waiting for the stage's worker)
separate from compute. The result keeps mean and p95 of each per
concurrency level, plus the mean MT batch size and the share of event-loop
ticks that ran more than 50 ms late (scraped from `/metrics` before and
after each level). The stage whose queue grows with concurrency is the
bottleneck; growing compute at constant queue means the hardware itself is
saturated (GPU/CPU contention).

**Before/after.** Run the same command against the server started two
ways, back to back, at similar load, under two `--name`s; the README shows
both tables. The STT spill-over comparison was made this way
(`default-stack` vs `stt-spillover`, `RVT_STT_SPILLOVER=faster-whisper`).
`--workers` matters above ~16 sessions: one Python process can't pace
dozens of real-time streams, and its lag would show up as server latency.

**Scaling it up.** `--sessions` takes any list; `--turns` sets duration;
`--audio-dir` points at any set of 16 kHz WAVs (more speakers, longer
turns, phone audio); `--url` targets any deployment (with `--api-key`).
Model choice is the server's settings (`RVT_STT_MODEL`, `RVT_MT_ENGINE`,
…); the server's `/readyz` (engines) is stored in the result.

## Stage benchmarks

```bash
uv run rvt bench stages --repeats 20 --batch-sizes 1,4,8,16 --name default
RVT_STT_ENGINE=faster-whisper uv run rvt bench stages --stages stt --name faster-whisper
```

Each engine is built from the same settings as the server, warmed up once,
then timed `--repeats` times (median and p95). STT is also run once over
every load-test clip to give a real-time factor. Run it with the server
stopped: it loads its own copy of the models.

## Accuracy eval

See [`docs/eval.md`](eval.md) for the full method. In short: a seeded
subset of FLORES-200 devtest (CC-BY-SA 4.0) is synthesised with `say` in the
source language, played through the running server (VAD → STT → MT → TTS),
and the translations are scored against the references with chrF++ and
BLEU (sacrebleu) and by an LLM judge (0–100, `claude -p` with
`claude-opus-5-5`, batched, cached). The same sentences go through MT alone
(text in, no speech) so the cost of the speech loop is visible, and the
transcripts are scored against the source text (WER) so ASR and MT errors
can be told apart. A phone-channel condition (8 kHz, 300–3400 Hz, μ-law,
line noise; `rvt.audio.phone_channel`) measures the gap on call audio.

## Reading the numbers honestly

- **Shared machine.** The development machine (Apple M5, 16 GB) runs other
  heavy jobs at the same time; their load is recorded in each result
  (`system_load_at_start`, per level for the load test). Compare runs only
  at similar load. Latency on an idle machine will be lower.
- **The hangover is in the number.** `endpoint_delay` (≈ `RVT_HANGOVER_MS`)
  is part of end-of-speech → first audio by design: it's what a listener
  waits. The per-stage table shows how much is endpointing vs models.
- **Synthetic speech.** Test audio is TTS, cleaner than real callers; the
  phone condition and WER make the gap to real audio partly visible, not
  zero.
