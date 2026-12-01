"""The `rvt` command line."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import typer

from .config import Settings
from .evaluation.cli import eval_app

app = typer.Typer(
    help="Real-time speech-to-speech translation: server, load test, eval.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")
bench_app = typer.Typer(help="Stage micro-benchmarks.", no_args_is_help=True)
app.add_typer(bench_app, name="bench")

STUB_ENGINES: dict[str, Any] = {
    "vad_engine": "energy",
    "stt_engine": "stub",
    "mt_engine": "stub",
    "tts_engine": "stub",
}


def _command_line() -> str:
    return "rvt " + " ".join(shlex.quote(a) for a in sys.argv[1:])


@app.callback()
def main() -> None:
    """Real-time speech-to-speech translation."""


@app.command()
def serve(
    host: str = typer.Option(None, help="Bind address (default RVT_HOST)."),
    port: int = typer.Option(None, help="Port (default RVT_PORT)."),
    stub: bool = typer.Option(
        False, help="Stub engines: no models, for wiring checks."
    ),
) -> None:
    """Run the WebSocket server (graceful drain on SIGTERM/SIGINT)."""
    import uvicorn

    from .logs import setup_logging
    from .server import create_app, drain

    settings = Settings(**(STUB_ENGINES if stub else {}))
    setup_logging(settings.log_level, settings.log_format)
    fastapi_app = create_app(settings)

    class DrainingServer(uvicorn.Server):
        """On the first SIGTERM/SIGINT, drain the app's sessions (finish
        queued turns, close with 1001) *before* uvicorn closes connections;
        a second signal exits at once."""

        _draining = False

        def handle_exit(self, sig: int, frame: Any) -> None:
            if self._draining or self.should_exit:
                return super().handle_exit(sig, frame)
            self._draining = True
            loop = asyncio.get_event_loop()

            async def drain_then_exit() -> None:
                await drain(fastapi_app.state.rvt)
                super(DrainingServer, self).handle_exit(sig, frame)

            loop.call_soon_threadsafe(lambda: loop.create_task(drain_then_exit()))

    config = uvicorn.Config(
        fastapi_app,
        host=host or settings.host,
        port=port or settings.port,
        log_config=None,
        ws_max_size=settings.max_message_bytes,
        timeout_graceful_shutdown=int(settings.shutdown_grace_s) or None,
    )
    DrainingServer(config).run()


@app.command("loadtest-audio")
def loadtest_audio(
    out: Path = typer.Option(Path("data/loadtest/en"), help="Output directory."),
) -> None:
    """Render the load-test sentences to 16 kHz WAV with macOS `say`."""
    from .loadtest import generate_audio

    paths = generate_audio(out)
    typer.echo(f"{len(paths)} clips in {out}")


@app.command()
def loadtest(
    url: str = typer.Option("ws://127.0.0.1:8780/v1/stream", help="Server URL."),
    sessions: str = typer.Option("1,4,8,16", help="Concurrency levels to sweep."),
    turns: int = typer.Option(5, help="Utterances per session."),
    audio_dir: Path = typer.Option(Path("data/loadtest/en"), help="WAV clips."),
    source_lang: str = typer.Option("en"),
    target_lang: str = typer.Option("es"),
    seed: int = typer.Option(0, help="Fixes clip order, start times and gaps."),
    ramp_s: float = typer.Option(5.0, help="Spread session starts over this."),
    cooldown_s: float = typer.Option(5.0, help="Pause between levels."),
    name: str = typer.Option("", help="Result name (default: timestamp)."),
    title: str = typer.Option("", help="Heading for the README table."),
    engines: str = typer.Option("", help="Engine description for the README."),
    api_key: str = typer.Option("", envvar="RVT_LOADTEST_API_KEY"),
    workers: int = typer.Option(
        1, help="Load-generator processes (use several above ~16 sessions)."
    ),
) -> None:
    """N concurrent real-time sessions; p50/p95 latency and completion rate."""
    from .loadtest import load_audio, run_level
    from .results import run_metadata, system_load, write_result

    clips = load_audio(audio_dir)
    levels = [int(x) for x in sessions.split(",") if x.strip()]
    meta = run_metadata(None)
    summaries = []
    for i, n in enumerate(levels):
        if i:
            asyncio.run(asyncio.sleep(cooldown_s))
        load = system_load()
        level = asyncio.run(
            run_level(
                url,
                clips,
                sessions=n,
                turns=turns,
                seed=seed,
                ramp_s=ramp_s,
                source_lang=source_lang,
                target_lang=target_lang,
                api_key=api_key,
                workers=workers,
            )
        )
        summary = level.summary() | {"system_load_at_start": load}
        summaries.append(summary)
        lat = summary["latency_ms"]
        typer.echo(
            f"sessions={n:>3} completed={summary['turns_completed']}/"
            f"{summary['turns_expected']} p50={lat['p50']} p95={lat['p95']} "
            f"p99={lat['p99']} ms  stt_q={summary['server_stages']['stt_queue']}"
            f"  mt_q={summary['server_stages']['mt_queue']}"
        )
    path = write_result(
        "loadtest",
        {
            "name": name or None,
            "title": title or name,
            "command": _command_line(),
            "meta": meta | {"system_load_at_end": system_load()},
            "params": {
                "url": url,
                "turns": turns,
                "seed": seed,
                "ramp_s": ramp_s,
                "workers": workers,
                "audio_dir": str(audio_dir),
                "clips": len(clips),
                "source_lang": source_lang,
                "target_lang": target_lang,
                "engines": engines,
                "server": _server_info(url),
            },
            "levels": summaries,
        },
        name=name,
    )
    typer.echo(f"wrote {path}")


def _server_info(url: str) -> dict:
    """The server's /readyz (engines) so results say what was measured."""
    import httpx

    base = url.replace("ws://", "http://").replace("wss://", "https://")
    base = base.rsplit("/v1/", 1)[0]
    try:
        return httpx.get(f"{base}/readyz", timeout=5).json()
    except (httpx.HTTPError, json.JSONDecodeError):
        return {}


@bench_app.command("stages")
def bench_stages(
    audio_dir: Path = typer.Option(Path("data/loadtest/en"), help="WAV clips."),
    repeats: int = typer.Option(20, help="Timed runs per measurement."),
    batch_sizes: str = typer.Option("1,4,8,16", help="MT batch sizes."),
    stages: str = typer.Option("stt,mt,tts", help="Which stages."),
    name: str = typer.Option("", help="Result name (default: timestamp)."),
) -> None:
    """Time each engine alone (in-process, after warm-up)."""
    from .bench import bench_mt, bench_stt, bench_tts
    from .loadtest import load_audio
    from .results import run_metadata, system_load, write_result

    settings = Settings()
    meta = run_metadata(settings)
    wanted = {s.strip() for s in stages.split(",")}
    payload: dict[str, Any] = {
        "name": name or None,
        "command": _command_line(),
        "params": {"repeats": repeats, "audio_dir": str(audio_dir)},
    }
    if "stt" in wanted:
        payload["stt"] = bench_stt(settings, load_audio(audio_dir), repeats)
        typer.echo(f"stt: {payload['stt']['one_clip']}")
    if "mt" in wanted:
        sizes = [int(x) for x in batch_sizes.split(",")]
        payload["mt"] = bench_mt(settings, repeats, sizes)
        typer.echo(f"mt: {payload['mt']}")
    if "tts" in wanted:
        payload["tts"] = bench_tts(settings, repeats)
        typer.echo(f"tts: {payload['tts']}")
    payload["meta"] = meta | {"system_load_at_end": system_load()}
    typer.echo(f"wrote {write_result('stages', payload, name=name)}")


@app.command()
def report(
    readme: Path = typer.Option(Path("README.md")),
    check: bool = typer.Option(False, help="Fail if the README is out of date."),
) -> None:
    """Regenerate the README results section from benchmarks/results/."""
    from .report import render, update_readme

    if check:
        from .report import END, START

        text = readme.read_text(encoding="utf-8")
        current = text.split(START, 1)[1].split(END, 1)[0].strip()
        if current != render().strip():
            typer.echo("README results are out of date: run `rvt report`", err=True)
            raise typer.Exit(1)
        typer.echo("README results are up to date")
        return
    changed = update_readme(readme)
    typer.echo("README updated" if changed else "README already up to date")


if __name__ == "__main__":
    app()
