# Accuracy eval

Two commands, both under `rvt eval`. Each writes one JSON file to
`benchmarks/results/` (with hardware, versions, git commit and settings) and
per-sentence outputs to `runs/eval/<name>/` (not committed).

Real models need the extras: `uv sync --extra models --extra mlx --extra eval`.

## `rvt eval flores`: text-only MT vs the full speech loop

```bash
rvt serve &   # the server under test (RVT_PORT etc. as usual)
rvt eval flores --name flores-devtest \
  --pairs en-es,en-de,en-hi,es-en --n 100 --seed 0 \
  --conditions clean,phone --phone-pairs en-es \
  --url ws://127.0.0.1:8765/v1/stream --sessions 8 --speed 3
```

**Scale and budget.** `--scale en-es:clean=100,en-es:phone=50` overrides `--n`
per pair and condition (always the first sentences of the same seeded order);
`--judge-n en-es:clean=50` judges only that many (others: none);
`--judge-max-calls` is a hard cap on judge calls, `--judge-concurrency` limits
parallel calls, and `--judge-text-cached-only` scores the text-only output from
the judge cache without new calls. The result records the scale per pair
(`meta.scale`: sentences run, sentences judged) and the command to scale up
(`params.scale_up`); scaling up reuses every cached sentence and judgement.

**Data.** [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200)
devtest (Meta; licence **CC-BY-SA 4.0**), downloaded on first use from
`https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` into
`data/flores200/` (not committed). 1012 sentences from Wikinews, Wikijunior and
Wikivoyage, professionally translated; the same id is the same sentence in every
language. A seeded subset of ids (`--n`, `--seed`) is used for every pair, and a
smaller subset is contained in a larger one with the same seed.

**Two paths, same sentences:**

1. **Text only.** The source text through NLLB in-process, split into sentences
   exactly like the server splits a transcript.
2. **Speech loop.** The source spoken by macOS `say` (16 kHz; voices per
   language in `src/rvt/languages.py`), streamed into the running server like a
   microphone by `rvt.client.run_session` (several sessions at once; `--speed`
   plays faster than real time, since latency isn't scored here). What the server
   sends back (`transcript`, `translation`) is scored. Condition `phone` sends
   the same audio through `rvt.audio.phone_channel` first (8 kHz, 300–3400 Hz,
   μ-law, −45 dB noise).

**Scores** (per pair and condition):

| Key | What |
|---|---|
| `chrf`, `bleu` | corpus chrF++ and BLEU (sacrebleu) of the speech-loop translation against the FLORES reference. BLEU uses the `flores200` SentencePiece tokenizer for Hindi, `13a` otherwise (`bleu_tokenize`). |
| `text_only_chrf`, `text_only_bleu` | the same for text-only MT. The gap is what speech costs. |
| `wer` | ASR word error rate of the server's transcript against the source text (lowercased, punctuation removed, word-level Levenshtein). Number formatting counts as an error ("$1000" vs "$1,000"). |
| `judge_mean`, `judge_median` (and `text_only_…`) | LLM judge, 0–100, meaning and fluency together, rubric in `src/rvt/evaluation/judge.py`. `claude -p` with `claude-opus-5-5`, 20 items per call, cached in `data/eval/judge-cache.jsonl`. An empty translation scores 0 without a call. |
| `completion_rate` | sentences whose turns all came back with a translation or a final event. |

Every sentence counts: a turn that never came back scores as an empty
translation and an empty transcript, so drops lower chrF, BLEU and the judge.

Text-only scores are always computed on exactly the sentence ids of the
speech-loop run they sit next to (`text_only_ids`), so the comparison is
like-for-like. For a non-clean condition, `clean_same_ids` repeats the clean
run's scores on exactly the same sentences, so the channel's cost is read off
directly.

The text-only path uses the speech-loop's MT engine (NLLB-200 distilled 600M,
greedy), so the gap between the two is the ASR (and the `say` voice), not a
different translator.

## `rvt eval glossary`: does the glossary hold?

```bash
rvt eval glossary --name glossary --targets es,de,hi
```

On an author-written set, `src/rvt/evaluation/data/glossary_en.jsonl` (MIT,
like the repo): 40 English business, medical and tech sentences, each with one
or two terms and the translation Spanish, German and Hindi must use. The whole
glossary is active for every sentence, like a session's glossary.

Three ways on the same sentences (text path, in-process `Pipeline.translate`):

- `no_enforcement`: plain MT. How often the model picks the house term itself.
- `placeholders`: terms swapped for `[T0]`… before MT and put back after, with
  the inline retry when a placeholder is lost (`inline_retries` counts them).
- `llm_repair`: the same, then `glossary_llm_repair` asks the LLM to fix what's
  still missing (`repair_calls`, `repaired_terms`).

`adherence` = required translations found in the output / terms expected,
ignoring case and accents. Whether the term was inflected to fit the sentence
is not scored.

## Results

The latest numbers, with their commands, are in `benchmarks/results/eval-*.json`
and `benchmarks/results/glossary-*.json`.
