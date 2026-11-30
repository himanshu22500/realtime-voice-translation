"""``rvt eval ...``: the accuracy eval commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer

eval_app = typer.Typer(
    help="Accuracy eval: FLORES-200 through the speech loop, glossary adherence.",
    no_args_is_help=True,
)


def _setup():
    from ..config import Settings
    from ..logs import setup_logging

    settings = Settings()
    setup_logging(settings.log_level, settings.log_format)
    return settings


def _nllb(settings):
    def make():
        from ..engines.mt import NllbTranslator

        return NllbTranslator(settings.mt_model, beam_size=settings.mt_beam_size)

    return make


@eval_app.command("flores")
def flores_cmd(
    name: str = typer.Option(
        ..., help="Run name: results and outputs are keyed by it."
    ),
    pairs: str = typer.Option(
        "en-es,en-de,en-hi,es-en", help="Comma-separated src-tgt."
    ),
    n: int = typer.Option(150, help="Sentences per pair (same ids for every pair)."),
    seed: int = typer.Option(0, help="Seed for the sentence subset."),
    conditions: str = typer.Option("clean", help="clean and/or phone."),
    phone_pairs: str = typer.Option(
        "", help="Pairs that also run non-clean conditions (default: all)."
    ),
    url: str = typer.Option("ws://127.0.0.1:8790/v1/stream", help="Server URL."),
    sessions: int = typer.Option(4, help="Concurrent sessions."),
    speed: float = typer.Option(3.0, help="Playback speed (latency isn't scored)."),
    turn_timeout_s: float = typer.Option(60.0, help="Max wait per utterance."),
    start_timeout_s: float = typer.Option(
        30.0, help="Max wait for the VAD to hear an utterance (server lag)."
    ),
    scale: str = typer.Option(
        "",
        help="Per pair:condition sentence counts overriding --n, "
        "e.g. en-es:clean=100,en-es:phone=50.",
    ),
    judge_n: str = typer.Option(
        "",
        help="Per pair:condition how many to judge, e.g. en-es:clean=50 "
        "(others: none). Empty: judge everything.",
    ),
    judge_concurrency: int = typer.Option(3, help="Judge calls at once."),
    judge_max_calls: int = typer.Option(0, help="Hard cap on judge calls (0: none)."),
    judge_text_cached_only: bool = typer.Option(
        False, help="Judge the text-only output from the cache only."
    ),
    server_note: str = typer.Option(
        "", help="How the server was started (recorded in the result)."
    ),
    judge: bool = typer.Option(True, "--judge/--no-judge", help="LLM judge."),
    judge_text: bool = typer.Option(
        True, "--judge-text/--no-judge-text", help="Judge the text-only MT too."
    ),
) -> None:
    """FLORES-200 devtest: text-only MT vs the full speech loop."""
    from ..llm import make_provider
    from .judge import Judge, JudgeCache
    from .run import FloresConfig, parse_pairs, parse_scale, run_flores

    settings = _setup()
    cfg = FloresConfig(
        pairs=parse_pairs(pairs),
        name=name,
        n=n,
        seed=seed,
        conditions=[c.strip() for c in conditions.split(",") if c.strip()],
        phone_pairs=parse_pairs(phone_pairs) if phone_pairs else None,
        url=url,
        sessions=sessions,
        speed=speed,
        turn_timeout_s=turn_timeout_s,
        judge=judge,
        judge_text=judge_text,
        server_note=server_note,
        start_timeout_s=start_timeout_s,
        scale=parse_scale(scale),
        judge_n=parse_scale(judge_n),
        judge_text_cached_only=judge_text_cached_only,
    )
    judge_obj = (
        Judge(
            make_provider(
                settings.llm_model,
                claude_bin=settings.claude_bin,
                timeout=max(settings.llm_timeout_s, 300),
            ),
            JudgeCache(),
            concurrency=judge_concurrency,
            max_calls=judge_max_calls or None,
        )
        if judge
        else None
    )
    path, payload = asyncio.run(
        run_flores(
            cfg, judge=judge_obj, make_translator=_nllb(settings), settings=settings
        )
    )
    typer.echo(json.dumps(payload["metrics"], indent=2, ensure_ascii=False))
    typer.echo(f"wrote {path}")


@eval_app.command("glossary")
def glossary_cmd(
    name: str = typer.Option(..., help="Run name."),
    targets: str = typer.Option("es,de,hi", help="Comma-separated target languages."),
    n: int = typer.Option(0, help="First n sentences (0: all)."),
    llm_repair: bool = typer.Option(
        True, "--llm-repair/--no-llm-repair", help="Also measure LLM repair."
    ),
    data: Path = typer.Option(None, help="Another glossary set (JSON lines)."),
) -> None:
    """Glossary adherence: no enforcement vs placeholders vs LLM repair."""
    from ..llm import make_provider
    from .glossary_eval import DATA, run_glossary

    settings = _setup()
    llm = (
        make_provider(
            settings.llm_model,
            claude_bin=settings.claude_bin,
            timeout=settings.llm_timeout_s,
        )
        if llm_repair
        else None
    )
    path, payload = asyncio.run(
        run_glossary(
            [t.strip() for t in targets.split(",") if t.strip()],
            name=name,
            n=n or None,
            llm_repair=llm_repair,
            make_translator=_nllb(settings),
            llm=llm,
            data=data or DATA,
        )
    )
    typer.echo(json.dumps(payload["metrics"], indent=2, ensure_ascii=False))
    typer.echo(f"wrote {path}")
