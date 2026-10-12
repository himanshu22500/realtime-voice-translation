# realtime-voice-translation

Real-time **speech-to-speech translation** over a WebSocket. You speak English
into a microphone or a phone line; the other side hears Spanish (or Hindi, or
German...) a moment after you stop talking.

The whole loop runs locally on a laptop: voice-activity detection, speech
recognition, machine translation and speech synthesis, with no cloud API key.
An optional LLM path, through the headless Claude Code CLI, enforces a glossary
and writes a summary when a conversation is handed over.

> **Status: MVP under construction.** Every performance number in this README
> comes from a script in this repo, with the command and the hardware next to
> it. Anything not measured yet is labelled **target**.

## Why this is hard

**The latency budget.** People expect an interpreter to start talking about a
second after they finish. That second is shared by everything in the chain:

| Stage | What it costs | Target |
|---|---|---|
| Endpointing | VAD must wait for *some* silence to know you've finished | 300–500 ms |
| Speech-to-text | decode the whole utterance once it's over | ≤ 300 ms |
| Translation | one sentence through a 600M-parameter model | ≤ 150 ms |
| Text-to-speech | only the **first** sentence has to be ready | ≤ 200 ms |
| Network + playback | 20 ms frames, no big buffers | ≤ 50 ms |
| **End of speech → first translated audio byte** | | **≤ 1.2 s p50 (target)** |

Every stage has to start the moment the previous one has *something*, not when
it's finished: TTS speaks sentence one while sentence two is still translating.

**Turn-taking.** "Has the speaker finished?" is a guess. Wait too little and a
pause mid-sentence cuts the speaker off, so half a thought gets translated. Wait
too long and the latency budget is gone before any model runs. The endpointer
here is a VAD state machine with a speech-start threshold, a minimum utterance
length, a silence hangover and a hard cap on turn length, all per session.

**Phone-quality audio.** Real calls are 8 kHz, band-limited to 300–3400 Hz,
μ-law compressed and noisy. Models trained on clean 16 kHz audio degrade on it.
The eval runs the same sentences clean and through a simulated phone channel,
so the gap is measured instead of guessed.

**Concurrency on one box.** Ten sessions share one STT model, one MT model and
one TTS engine. Inference is serialized on the GPU, so the queue in front of
each model, not the model, decides the p95. Each stage reports its queue wait
separately from its compute time, which is how the load test finds the
bottleneck.

## Architecture

```mermaid
flowchart LR
    subgraph Client["Client (browser demo / load tester)"]
        MIC["Mic, 16 kHz PCM16<br/>20 ms frames"] --> WSOUT((WebSocket))
        WSIN((WebSocket)) --> SPK["Playback<br/>PCM16 chunks"]
    end

    subgraph Server["FastAPI server, one asyncio task per session"]
        direction LR
        WSOUT --> FR["Reframer"] --> VAD["VAD endpointer<br/>Silero ONNX / WebRTC"]
        VAD -- "turn audio" --> Q[["Turn queue"]]
        Q --> STT["STT<br/>mlx-whisper / faster-whisper"]
        STT --> MT["MT<br/>NLLB-200 on CTranslate2<br/>+ glossary placeholders"]
        MT -. "glossary miss<br/>(optional)" .-> LLM["LLM path<br/>claude -p"]
        MT --> SEG["Sentence splitter"]
        SEG --> TTS["TTS<br/>Piper / macOS say"]
        TTS -- "first chunk first" --> WSIN
        STORE[("Session store<br/>memory / Redis")]
        VAD & STT & MT & TTS -. "OTel span per stage" .-> OBS["Prometheus /metrics<br/>per-turn timings"]
        Server -. "handover" .-> SUM["Summary<br/>claude -p"]
    end
```

The protocol is plain WebSocket: binary messages are PCM16 audio in both
directions, text messages are JSON control and events (`config`, `transcript`,
`translation`, `audio_start`, `turn_metrics`, `summary`...).

## Design decisions

These are logged with their reasons in [`docs/decisions.md`](docs/decisions.md).

- **Cascade, not end-to-end.** STT → MT → TTS, each swappable. A cascade can be
  measured stage by stage, the glossary can be enforced on text, and each
  stage can use the best small model for the job.
- **Local models first.** NLLB-200 (600M, int8 on CTranslate2) translates any
  pair of 200 languages from one model, so switching languages mid-call costs
  nothing. Whisper runs on the Apple GPU through MLX where available.
- **The LLM is off the hot path.** A `claude -p` call takes seconds, so the
  real-time path never waits on it. It's used for glossary repair when local MT
  drops a term (opt-in) and for the handover summary.
- **Glossary by placeholders.** Listed terms are swapped for placeholders
  before MT and the required translation is put back afterwards, then checked.
  The eval reports glossary adherence as a number.
- **Stream the first sentence.** The translation is split into sentences and
  TTS starts on the first one; audio is sent in small chunks as soon as it
  exists.
- **Measure from the client.** The headline latency is measured by the client:
  from the end of the last speech sample it sent to the first translated audio
  byte it received. That includes endpointing, queueing and the network.
- **Everything behind an interface, everything testable offline.** VAD, STT,
  MT, TTS, the LLM provider and the session store are protocols with stub
  implementations, so the test suite runs in CI without models or network.

## Results

Nothing is measured yet. The load test and the accuracy eval will fill this
section, each number with its command and hardware.

| Metric | Value | How |
|---|---|---|
| End of speech → first audio byte, p50 / p95, 1 session | **target** ≤ 1.2 s / ≤ 1.8 s | load test |
| Same, 8 concurrent sessions | **target** p95 ≤ 2.5 s | load test |
| Turn completion rate under load | **target** ≥ 99% | load test |
| chrF / BLEU, FLORES-200 en→es, through the speech loop | **target** within 10 chrF of text-only MT | eval |
| LLM-as-judge adequacy, 0–100 | **target** ≥ 80 | eval |
| Glossary adherence | **target** 100% | eval |

## Roadmap

- [ ] Core pipeline: VAD endpointing, STT, MT, TTS behind interfaces, offline tests
- [ ] FastAPI WebSocket server, per-session language pair, live switching
- [ ] Glossary enforcement and handover summary (Claude Code CLI provider)
- [ ] OpenTelemetry span per stage, Prometheus `/metrics`, per-turn timings
- [ ] Optional Redis session store
- [ ] Browser demo: mic → WebSocket → playback
- [ ] Load test: N synthetic sessions, p50/p95, completion rate, bottleneck found
- [ ] Accuracy eval: FLORES-200 subset, chrF/BLEU, LLM-as-judge
- [ ] Streaming STT partials during speech
- [ ] Barge-in: stop playback when the listener starts talking
- [ ] Telephony bridge (Twilio Media Streams / SIP, 8 kHz μ-law)

## Licence

Code: MIT. Models and datasets keep their own licences, listed where they are
downloaded (NLLB-200 weights are CC-BY-NC-4.0, so this project is for
non-commercial use as shipped).
