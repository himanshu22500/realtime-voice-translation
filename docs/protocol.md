# WebSocket protocol

One WebSocket per conversation: `ws://<host>:<port>/v1/stream`.

Optional query parameters set the session up without a `start` message:
`session_id`, `source_lang`, `target_lang` (ISO 639-1 codes, see
`GET /v1/languages`).

Binary messages carry audio in both directions. Text messages are JSON objects
with a `type`. Unknown `type`s get an `error` event; the socket stays open.

## Audio

- **Client → server:** PCM16 little-endian, mono, **16 kHz**. Any message size
  works; 20 ms frames (640 bytes) are recommended. Keep streaming (silence
  included) while the session is open, like a microphone: the end of a turn is
  detected from the silence after speech.
- **Server → client:** PCM16 little-endian, mono, at the `sample_rate` given in
  the turn's `audio_start` event (Piper voices are 22050 Hz, `say` output is
  22050 Hz too). Audio for one turn arrives between `audio_start` and
  `audio_end`. Turns are answered in order, one at a time per session.

## Client → server (JSON)

| `type` | Fields | Effect |
|---|---|---|
| `start` | `session_id?`, `source_lang?`, `target_lang?`, `glossary?` (`{term: translation}`) | Configure or resume a session. Optional; must come first if sent. |
| `config` | `source_lang?`, `target_lang?` | Switch languages live. Applies from the next turn. Answered with `config`. |
| `glossary` | `terms` (`{term: translation}`), `source_lang?`, `target_lang?` | Replace the glossary for a language pair (default: the current pair). Answered with `glossary`. |
| `end_turn` | | End the current turn now (push-to-talk release). |
| `handover` | `language?` | Summarise the conversation so far. Answered with `summary`. The session stays open. |
| `ping` | | Answered with `pong`. |

## Server → client (JSON)

| `type` | Fields |
|---|---|
| `ready` | `session_id`, `source_lang`, `target_lang`, `input_sample_rate` (16000), `glossary` |
| `vad` | `event` (`speech_start` / `speech_end`), `turn` |
| `transcript` | `turn`, `text`, `language` |
| `translation` | `turn`, `text`, `source_lang`, `target_lang`, `glossary` (`{"applied": [...], "missed": [...], "repaired": [...]}`; `repaired` ⊆ `applied`, fixed by the LLM) |
| `audio_start` | `turn`, `sample_rate`, `encoding` (`pcm_s16le`) |
| `audio_end` | `turn` |
| `turn_dropped` | `turn`, `reason`: `no speech recognised`, `overloaded` (backpressure), `timeout`, `draining`, `error: …` |
| `turn_metrics` | `turn`, `timings_ms` (see below) |
| `config` | `source_lang`, `target_lang` |
| `glossary` | `source_lang`, `target_lang`, `terms` |
| `summary` | `text`, `source` (`llm` / `extractive`), `turns` |
| `pong` | |
| `error` | `message` |

A turn is **complete** when its `audio_end` or `turn_dropped` arrives.

### `turn_metrics.timings_ms`

All measured on the server, in milliseconds:

- `speech_ms`: length of the turn's speech.
- `endpoint_delay`: last speech frame received → turn end decided (the VAD
  hangover).
- `stt_queue`, `stt`: wait for the STT worker, then decoding.
- `mt_queue`, `mt`: the same for translation (batched across sessions).
- `tts_queue`, `tts_first`: wait for a TTS worker, then synthesis of the
  first sentence (its audio is sent as soon as it's done).
- `eos_to_first_audio`: last speech frame received → first translated audio
  byte sent. **The headline number** (the client measures its own version,
  including the network).
- `total`: last speech frame received → last audio byte sent.
