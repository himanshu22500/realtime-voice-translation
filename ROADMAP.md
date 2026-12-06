# Roadmap

`realtime-voice-translation` turns speech in one language into speech in
another over a WebSocket, fast enough for a conversation, on hardware you
control. Direction, not a task list: claimable work lives in GitHub Issues.

## Principles

- **Latency is the product.** The number that matters is end of speech →
  first translated audio byte, measured by the client. Every change that can
  move it is measured with `rvt loadtest` before and after.
- **Local first, no keys required.** The default stack runs entirely on one
  machine. Cloud APIs and LLMs are optional adapters, never requirements.
- **The LLM stays off the hot path.** It summarises, repairs glossary misses
  on request, and judges evals. The real-time loop never waits on it.
- **Measured, not claimed.** Numbers come from scripts with their hardware
  and machine load recorded next to them.
- **Swappable stages.** VAD, STT, MT and TTS are interfaces; the best small
  model for each job wins.

## Now

- Phone audio: the eval completes 62% of phone-channel sentences, mostly
  because Silero VAD at 16 kHz misses band-limited speech. Try a lower
  threshold or 8 kHz Silero for phone sessions, or WebRTC VAD; re-run
  `rvt eval flores --conditions phone`.
- Throughput per GPU: from 8 sessions Whisper and NLLB contend for the one
  GPU (`loadtest-default-stack.json`); CPU spill-over for STT measured worse
  (`docs/decisions.md`). Next: batched Whisper decoding across sessions.
- Cut the fixed cost of endpointing: adaptive hangover (shorter after a
  falling pitch or a full sentence, longer mid-clause).
- STT partials during speech, so MT can start on the first clause before
  the speaker finishes (incremental decoding with a rolling window).
- Barge-in: stop translated playback when the listener starts talking.

## Next

- Telephony bridge: Twilio Media Streams / SIP at 8 kHz μ-law, using the
  phone-channel numbers from the eval as the baseline.
- Two-way mode on one stream: detect which of the two session languages was
  spoken and translate in the other direction.
- STT and MT on separate devices (two GPUs, or STT on a dedicated
  accelerator) where the host has them.
- Streaming TTS below the sentence level for long first sentences.
- Per-tenant API keys with quotas; usage metrics per key.

## Later

- Speaker voice preservation (voice-cloning TTS), with consent controls.
- Domain adaptation of MT from a session's glossary and corrections.
- Kubernetes manifests with GPU node pools and session-affinity routing.

## Done

See the README's roadmap checklist and `docs/decisions.md` for what shipped
and why.
