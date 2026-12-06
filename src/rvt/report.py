"""Generate the README's results section from ``benchmarks/results/*.json``.

The tables between ``<!-- results:start -->`` and ``<!-- results:end -->`` in
README.md are rewritten by ``rvt report``; nothing in them is typed by hand.
Each table says which file it came from, the command that made it and the
hardware and machine load at the time.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .results import load_results

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _hw(meta: dict) -> str:
    hw = meta.get("hardware", {})
    load = meta.get("system_load_at_start", {})
    bits = [
        str(hw.get("cpu") or hw.get("machine") or "?"),
        f"{hw.get('memory_gb')} GB" if hw.get("memory_gb") else "",
        str(hw.get("os") or hw.get("system") or ""),
    ]
    text = ", ".join(b for b in bits if b)
    if load.get("loadavg_1m") is not None:
        text += f"; load avg {load['loadavg_1m']} (1 min) at start"
        if load.get("swap_used_mb") is not None:
            text += f", swap used {load['swap_used_mb'] / 1024:.1f} GB"
    return text


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.1f}{suffix}" if abs(value) >= 10 else f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def _source(result: dict) -> str:
    meta = result.get("meta", {})
    lines = [
        f"<sub>Source: `{Path(result['_file']).as_posix()}` · "
        f"commit `{meta.get('git_commit', '?')}` · {meta.get('timestamp', '?')}<br>",
        f"Command: `{result.get('command', '?')}`<br>",
        f"Hardware: {_hw(meta)}</sub>",
    ]
    return "\n".join(lines)


def _latest(results: list[dict], kind: str) -> list[dict]:
    """The newest result per name for one kind."""
    by_name: dict[str, dict] = {}
    for r in results:
        if r.get("kind") != kind:
            continue
        name = r.get("name") or r["_file"]
        if name not in by_name or r["_file"] > by_name[name]["_file"]:
            by_name[name] = r
    return sorted(by_name.values(), key=lambda r: r["_file"])


def _engines(split: dict | None) -> str:
    if not split:
        return "–"
    ranked = sorted(split.items(), key=lambda kv: -kv[1])
    return ", ".join(f"{k} {v}" for k, v in ranked)


def loadtest_table(result: dict) -> str:
    params = result.get("params", {})
    rows = [
        f"**{result.get('title') or result.get('name')}**: "
        f"{params.get('source_lang')}→{params.get('target_lang')}, "
        f"{params.get('turns')} turns per session, real-time audio, "
        f"engines {params.get('engines', '?')}",
        "",
        "| Sessions | Turns | Completed | p50 | p95 | p99 | STT queue / compute (mean) "
        "| MT queue / compute (mean) | MT batch (mean) | Turns per STT engine |",
        "|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for level in result.get("levels", []):
        lat = level.get("latency_ms", {})
        st = level.get("server_stages", {})

        def qc(stage: str, compute_key: str, st: dict = st) -> str:
            q = st.get(f"{stage}_queue", {}).get("mean_ms")
            c = st.get(compute_key, {}).get("mean_ms")
            return f"{_fmt(q, ' ms')} / {_fmt(c, ' ms')}"

        rows.append(
            f"| {level['sessions']} | {level['turns_expected']} "
            f"| {_fmt((level.get('completion_rate') or 0) * 100, '%')} "
            f"| {_fmt(lat.get('p50'), ' ms')} | {_fmt(lat.get('p95'), ' ms')} "
            f"| {_fmt(lat.get('p99'), ' ms')} | {qc('stt', 'stt')} | {qc('mt', 'mt')} "
            f"| {_fmt(level.get('mt_batch_size_mean'))} "
            f"| {_engines(level.get('stt_turns_by_engine'))} |"
        )
    rows += ["", _source(result)]
    return "\n".join(rows)


def stages_table(result: dict) -> str:
    stt, mt, tts = result.get("stt", {}), result.get("mt", {}), result.get("tts", {})
    rows = [
        "| Stage | Engine | What | p50 | p95 |",
        "|---|---|---|---:|---:|",
    ]
    if stt:
        one = stt.get("one_clip", {})
        rows.append(
            f"| STT | {stt.get('engine')} ({stt.get('model')}) "
            f"| one {one.get('audio_s')} s utterance "
            f"| {_fmt(one.get('p50_ms'), ' ms')} | {_fmt(one.get('p95_ms'), ' ms')} |"
        )
        allc = stt.get("all_clips", {})
        rows.append(
            f"| STT | {stt.get('engine')} | {allc.get('n')} utterances, "
            f"real-time factor {allc.get('real_time_factor')} "
            f"| {_fmt(allc.get('p50_ms'), ' ms')} | {_fmt(allc.get('p95_ms'), ' ms')} |"
        )
    for key, value in mt.items():
        if key.startswith("batch_"):
            rows.append(
                f"| MT | {mt.get('engine')} {mt.get('device', '')} "
                f"| batch of {key[6:]} ({_fmt(value.get('ms_per_sentence'), ' ms')}"
                f"/sentence) | {_fmt(value.get('p50_ms'), ' ms')} "
                f"| {_fmt(value.get('p95_ms'), ' ms')} |"
            )
    if tts:
        fc = tts.get("first_chunk", {})
        rows.append(
            f"| TTS | {tts.get('engine')} | first audio chunk ({tts.get('language')}) "
            f"| {_fmt(fc.get('p50_ms'), ' ms')} | {_fmt(fc.get('p95_ms'), ' ms')} |"
        )
    rows += ["", _source(result)]
    return "\n".join(rows)


def _pct(value: Any) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _pair_text(speech: Any, text: Any) -> str:
    return f"{_fmt(speech)} / {_fmt(text)}"


def eval_table(result: dict) -> str:
    rows = [
        "| Pair | Audio | n | Completed | chrF++ speech / text-only "
        "| BLEU speech / text-only | ASR WER | LLM judge 0–100 speech / text-only |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pair, conditions in (result.get("metrics") or {}).items():
        if not isinstance(conditions, dict):
            continue
        for condition, m in conditions.items():
            if not isinstance(m, dict):
                continue
            judge = "–"
            if m.get("judge_mean") is not None:
                judge = (
                    f"{_pair_text(m.get('judge_mean'), m.get('text_only_judge_mean'))}"
                    f" (n={m.get('judge_n')})"
                )
            rows.append(
                f"| {pair} | {condition} | {m.get('n')} "
                f"| {_pct(m.get('completion_rate'))} "
                f"| {_pair_text(m.get('chrf'), m.get('text_only_chrf'))} "
                f"| {_pair_text(m.get('bleu'), m.get('text_only_bleu'))} "
                f"| {_pct(m.get('wer'))} | {judge} |"
            )
            same = m.get("clean_same_ids")
            if isinstance(same, dict):
                rows.append(
                    f"| {pair} | clean, same {same.get('n')} sentences "
                    f"| {same.get('n')} | {_pct(same.get('completion_rate'))} "
                    f"| {_fmt(same.get('chrf'))} | {_fmt(same.get('bleu'))} "
                    f"| {_pct(same.get('wer'))} | – |"
                )
    rows += [
        "",
        "Text-only: the same MT engine on the reference source text, same "
        "sentence ids. ASR WER: transcript vs source text.",
    ]
    scale_up = (result.get("params") or {}).get("scale_up")
    if scale_up:
        rows += ["", f"Scale up (reuses cached rows and judgements): `{scale_up}`"]
    rows += ["", _source(result)]
    return "\n".join(rows)


def glossary_table(result: dict) -> str:
    rows = [
        "| Pair | Sentences | Terms | NLLB alone | Placeholders + inline retry "
        "| Inline retries |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair, m in (result.get("metrics") or {}).items():
        if not isinstance(m, dict):
            continue
        base = m.get("no_enforcement") or {}
        enforced = m.get("placeholders") or {}
        terms = m.get("terms_expected")

        def cell(d: dict, terms: Any = terms) -> str:
            if d.get("adherence") is None:
                return "–"
            return f"{_pct(d['adherence'])} ({d.get('present')}/{terms})"

        rows.append(
            f"| {pair} | {m.get('sentences', '–')} | {terms} | {cell(base)} "
            f"| {cell(enforced)} | {enforced.get('inline_retries', '–')} |"
        )
    rows += ["", _source(result)]
    return "\n".join(rows)


def render(results_dir: Path | None = None) -> str:
    results = load_results(results_dir)
    parts = [
        "_Generated by `uv run rvt report` from `benchmarks/results/`. "
        "Method: [docs/benchmarks.md](docs/benchmarks.md)._",
    ]
    loadtests = [r for r in _latest(results, "loadtest") if not r.get("hidden")]
    if loadtests:
        parts += ["", "### Latency under load (end of speech → first translated audio)"]
        for r in loadtests:
            parts += ["", loadtest_table(r)]
    stages = _latest(results, "stages")
    if stages:
        parts += ["", "### Stage benchmarks (each engine alone)"]
        for r in stages:
            parts += ["", stages_table(r)]
    evals = [r for r in _latest(results, "eval") if not r.get("hidden")]
    if evals:
        parts += ["", "### Accuracy through the full speech loop (FLORES-200 devtest)"]
        for r in evals:
            parts += ["", eval_table(r)]
    gloss = _latest(results, "glossary")
    if gloss:
        parts += ["", "### Glossary adherence"]
        for r in gloss:
            parts += ["", glossary_table(r)]
    if len(parts) == 1:
        parts += ["", "No results yet."]
    return "\n".join(parts)


def update_readme(readme: Path, results_dir: Path | None = None) -> bool:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} … {END} section")
    block = f"{START}\n{render(results_dir)}\n{END}"
    new = re.sub(
        re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S
    )
    if new != text:
        readme.write_text(new, encoding="utf-8")
        return True
    return False
