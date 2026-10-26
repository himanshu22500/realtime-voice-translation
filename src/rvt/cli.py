"""The `rvt` command line."""

from __future__ import annotations

import typer

from .config import Settings

app = typer.Typer(
    help="Real-time speech-to-speech translation: server, load test, eval.",
    no_args_is_help=True,
)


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
    """Run the WebSocket server."""
    import uvicorn

    from .logs import setup_logging
    from .server import create_app

    overrides = {}
    if stub:
        overrides = {
            "vad_engine": "energy",
            "stt_engine": "stub",
            "mt_engine": "stub",
            "tts_engine": "stub",
        }
    settings = Settings(**overrides)
    setup_logging(settings.log_level, settings.log_format)
    uvicorn.run(
        create_app(settings),
        host=host or settings.host,
        port=port or settings.port,
        log_config=None,
        ws_max_size=settings.max_message_bytes,
        timeout_graceful_shutdown=int(settings.shutdown_grace_s) or None,
    )


if __name__ == "__main__":
    app()
