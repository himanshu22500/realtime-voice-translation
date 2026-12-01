"""The FastAPI app: one WebSocket per conversation (see docs/protocol.md).

Per connection a ``Conversation`` runs two tasks: the receive loop (audio →
VAD → endpointer, control messages) and a turn worker that takes finished
turns off a bounded queue and runs them through the pipeline in order. The
bounded queue is the backpressure: if a session's turns pile up faster than
they can be translated, new ones are shed with ``turn_dropped`` instead of
growing latency without limit.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from opentelemetry import trace

from . import __version__
from .audio import SAMPLE_RATE, Reframer
from .config import Settings, get_settings
from .endpointing import EndpointConfig, Endpointer, SpeechStart, TurnEnd
from .engines.base import Engines
from .languages import LANGUAGES, UnknownLanguage, get_language
from .llm import LLMProvider
from .pipeline import Pipeline
from .session import SessionState, SessionStore, TurnRecord, make_store
from .summary import summarize
from .telemetry import Metrics, make_tracer, watch_loop_lag

_LOG = logging.getLogger("rvt.server")

# WebSocket close codes (RFC 6455 + IANA registry).
CLOSE_POLICY = 1008  # auth failed
CLOSE_TOO_BIG = 1009
CLOSE_GOING_AWAY = 1001  # server shutting down
CLOSE_TRY_AGAIN = 1013  # overloaded / not ready


@dataclass
class AppState:
    settings: Settings
    store: SessionStore
    metrics: Metrics
    tracer: trace.Tracer
    llm: LLMProvider | None
    engines: Engines | None = None
    pipeline: Pipeline | None = None
    ready: bool = False
    draining: bool = False
    startup_error: str = ""
    conversations: set[Conversation] = field(default_factory=set)


def _authorized(settings: Settings, headers: Any, query: Any) -> bool:
    keys = settings.api_key_set
    if not keys:
        return True
    given = query.get("api_key") or headers.get("x-api-key") or ""
    auth = headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        given = auth[7:].strip()
    return any(hmac.compare_digest(given.encode(), k.encode()) for k in keys)


class Conversation:
    def __init__(self, app: AppState, ws: WebSocket, state: SessionState) -> None:
        self.app = app
        self.ws = ws
        self.state = state
        s = app.settings
        assert app.engines is not None and app.pipeline is not None
        self.pipeline = app.pipeline
        self.vad = app.engines.new_vad()
        self.reframer = Reframer(self.vad.frame_samples)
        self.endpointer = Endpointer(
            self.vad.frame_samples,
            EndpointConfig(
                threshold=s.vad_threshold if s.vad_engine == "silero" else 0.5,
                min_speech_ms=s.min_speech_ms,
                hangover_ms=s.hangover_ms,
                pre_roll_ms=s.pre_roll_ms,
                max_turn_ms=s.max_turn_ms,
            ),
        )
        self.turns: asyncio.Queue[TurnEnd] = asyncio.Queue(maxsize=s.max_queued_turns)
        self._send_lock = asyncio.Lock()
        self._background: set[asyncio.Task] = set()
        self.closed = False
        self.busy = False  # a turn is in the pipeline right now
        # This connection's turns, so a handover still works if the store
        # (Redis) is unreachable.
        self.local_history: list[TurnRecord] = []

    @property
    def idle(self) -> bool:
        return not self.busy and self.turns.empty()

    # --- sending ---------------------------------------------------------------- #

    async def send_json(self, payload: dict) -> None:
        if self.closed:
            return
        async with self._send_lock:
            await self.ws.send_text(json.dumps(payload, ensure_ascii=False))

    async def send_bytes(self, data: bytes) -> None:
        if self.closed:
            return
        async with self._send_lock:
            await self.ws.send_bytes(data)

    def _log_extra(self, **more: Any) -> dict:
        return {"session_id": self.state.id, **more}

    # --- main loop --------------------------------------------------------------- #

    async def run(self) -> None:
        worker = asyncio.create_task(self._turn_worker(), name=f"turns-{self.state.id}")
        try:
            await self._receive_loop()
        finally:
            self.closed = True
            worker.cancel()
            for task in list(self._background):
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await worker

    async def _receive_loop(self) -> None:
        idle = self.app.settings.idle_timeout_s
        while True:
            try:
                message = await asyncio.wait_for(self.ws.receive(), idle)
            except TimeoutError:
                await self.send_json({"type": "error", "message": "idle timeout"})
                await self.ws.close(code=CLOSE_GOING_AWAY, reason="idle timeout")
                return
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                await self._on_audio(message["bytes"])
            elif message.get("text") is not None:
                await self._on_control(message["text"])

    async def _on_audio(self, data: bytes) -> None:
        if len(data) > self.app.settings.max_message_bytes:
            await self.send_json(
                {"type": "error", "message": "audio message too large"}
            )
            return
        now = time.perf_counter()
        frames = list(self.reframer.push(data))
        if not frames:
            return
        runner = self.pipeline.vad_runner
        if runner is None:
            probs = [self.vad.speech_prob(f) for f in frames]
        else:
            # Off the event loop; this session's messages are still handled
            # in order because the receive loop awaits each one.
            probs, _ = await runner.run(_vad_probs, self.vad, frames)
        for frame, prob in zip(frames, probs, strict=True):
            for event in self.endpointer.push(frame, prob, now):
                await self._on_vad_event(event)

    async def _on_vad_event(self, event: object) -> None:
        if isinstance(event, SpeechStart):
            await self.send_json(
                {"type": "vad", "event": "speech_start", "turn": event.turn}
            )
        elif isinstance(event, TurnEnd):
            await self.send_json(
                {"type": "vad", "event": "speech_end", "turn": event.turn}
            )
            if self.app.draining:
                await self.send_json(
                    {"type": "turn_dropped", "turn": event.turn, "reason": "draining"}
                )
                return
            try:
                self.turns.put_nowait(event)
            except asyncio.QueueFull:
                # Backpressure: shed the new turn rather than queue unbounded.
                self.app.metrics.turns.labels("shed").inc()
                _LOG.warning("turn shed", extra=self._log_extra(turn=event.turn))
                await self.send_json(
                    {"type": "turn_dropped", "turn": event.turn, "reason": "overloaded"}
                )

    async def _turn_worker(self) -> None:
        timeout = self.app.settings.turn_timeout_s
        while True:
            turn = await self.turns.get()
            state = self.state.model_copy(deep=True)  # config as of this turn
            self.busy = True
            try:
                outcome = await asyncio.wait_for(
                    self.pipeline.run_turn(
                        turn, state, self.send_json, self.send_bytes
                    ),
                    timeout,
                )
            except TimeoutError:
                self.app.metrics.turns.labels("timeout").inc()
                _LOG.error("turn timed out", extra=self._log_extra(turn=turn.turn))
                await self.send_json(
                    {"type": "turn_dropped", "turn": turn.turn, "reason": "timeout"}
                )
                continue
            except Exception as exc:
                if self.closed:
                    return
                self.app.metrics.turns.labels("failed").inc()
                _LOG.exception("turn failed", extra=self._log_extra(turn=turn.turn))
                await self.send_json(
                    {
                        "type": "turn_dropped",
                        "turn": turn.turn,
                        "reason": f"error: {exc}",
                    }
                )
                continue
            finally:
                self.busy = False
            if outcome.status == "completed":
                self.state.turns += 1
                record = TurnRecord(
                    turn=turn.turn,
                    source_lang=state.source_lang,
                    target_lang=state.target_lang,
                    source_text=outcome.source_text,
                    target_text=outcome.target_text,
                )
                self.local_history.append(record)
                _LOG.info(
                    "turn completed",
                    extra=self._log_extra(
                        turn=turn.turn, timings_ms=outcome.timings_ms
                    ),
                )
                # The history is for the handover summary; a store outage
                # must not stop the conversation itself.
                try:
                    await self.app.store.append_turn(self.state.id, record)
                    await self.app.store.save(self.state)
                except Exception:
                    self.app.metrics.store_errors.inc()
                    _LOG.exception(
                        "session store write failed",
                        extra=self._log_extra(turn=turn.turn),
                    )

    # --- control messages --------------------------------------------------------- #

    async def _on_control(self, text: str) -> None:
        try:
            msg = json.loads(text)
            kind = msg.get("type")
        except (json.JSONDecodeError, AttributeError):
            await self.send_json({"type": "error", "message": "invalid JSON"})
            return
        try:
            if kind == "config":
                await self._set_languages(
                    msg.get("source_lang"), msg.get("target_lang")
                )
                await self.send_json(
                    {
                        "type": "config",
                        "source_lang": self.state.source_lang,
                        "target_lang": self.state.target_lang,
                    }
                )
            elif kind == "glossary":
                await self._set_glossary(msg)
            elif kind == "end_turn":
                turn = self.endpointer.force_end(time.perf_counter())
                if turn is not None:
                    await self._on_vad_event(turn)
            elif kind == "handover":
                task = asyncio.create_task(self._handover(msg.get("language")))
                self._background.add(task)
                task.add_done_callback(self._background.discard)
            elif kind == "ping":
                await self.send_json({"type": "pong"})
            elif kind == "start":
                await self.send_json(
                    {"type": "error", "message": "start must be the first message"}
                )
            else:
                await self.send_json(
                    {"type": "error", "message": f"unknown type {kind!r}"}
                )
        except (UnknownLanguage, ValueError) as exc:
            await self.send_json({"type": "error", "message": str(exc)})
        except Exception:
            # e.g. the session store is down: the change applies in memory.
            self.app.metrics.store_errors.inc()
            _LOG.exception("control message failed", extra=self._log_extra())
            await self.send_json(
                {"type": "error", "message": "session store unavailable"}
            )

    async def _set_languages(self, source: str | None, target: str | None) -> None:
        if source:
            self.state.source_lang = get_language(source).code
        if target:
            self.state.target_lang = get_language(target).code
        await self.app.store.save(self.state)

    async def _set_glossary(self, msg: dict) -> None:
        terms = msg.get("terms") or {}
        if not isinstance(terms, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in terms.items()
        ):
            raise ValueError("glossary terms must be an object of strings")
        if len(terms) > 500:
            raise ValueError("at most 500 glossary terms")
        src = get_language(msg.get("source_lang") or self.state.source_lang).code
        tgt = get_language(msg.get("target_lang") or self.state.target_lang).code
        self.state.glossaries[f"{src}-{tgt}"] = {
            k.strip(): v.strip() for k, v in terms.items() if k.strip() and v.strip()
        }
        await self.app.store.save(self.state)
        await self.send_json(
            {
                "type": "glossary",
                "source_lang": src,
                "target_lang": tgt,
                "terms": self.state.glossaries[f"{src}-{tgt}"],
            }
        )

    async def _handover(self, language: str | None) -> None:
        try:
            history = await self.app.store.history(self.state.id)
        except Exception:
            self.app.metrics.store_errors.inc()
            _LOG.exception("store read failed; summarising this connection only")
            history = []
        if len(history) < len(self.local_history):
            history = list(self.local_history)
        lang = get_language(language).code if language else self.state.source_lang
        with self.app.tracer.start_as_current_span("handover.summary"):
            text, source = await summarize(
                history, self.app.llm, lang, retries=self.app.settings.llm_retries
            )
        await self.send_json(
            {"type": "summary", "text": text, "source": source, "turns": len(history)}
        )


async def _open_session(
    app: AppState, ws: WebSocket
) -> tuple[SessionState, bytes | None] | None:
    """Read an optional `start` message (or query params) and load/create the
    session. Audio sent before `start` is not lost: it's handled after."""
    q = ws.query_params
    params: dict[str, Any] = {
        "session_id": q.get("session_id"),
        "source_lang": q.get("source_lang"),
        "target_lang": q.get("target_lang"),
    }
    first: dict | None = None
    try:
        message = await asyncio.wait_for(ws.receive(), 10.0)
    except TimeoutError:
        await ws.close(code=CLOSE_GOING_AWAY, reason="no start message")
        return None
    if message["type"] == "websocket.disconnect":
        return None
    pending_audio = message.get("bytes")
    if message.get("text") is not None:
        try:
            first = json.loads(message["text"])
        except json.JSONDecodeError:
            first = None
        if not isinstance(first, dict) or first.get("type") != "start":
            await ws.send_text(
                json.dumps({"type": "error", "message": "send start first"})
            )
            await ws.close(code=CLOSE_POLICY)
            return None
        params.update({k: v for k, v in first.items() if v is not None})

    settings = app.settings
    session_id = str(params.get("session_id") or "").strip()[:64]
    state = None
    if session_id:
        try:
            state = await app.store.load(session_id)
        except Exception:  # store down: start fresh, in memory
            app.metrics.store_errors.inc()
            _LOG.exception(
                "session store load failed", extra={"session_id": session_id}
            )
    if state is None:
        state = SessionState(
            source_lang=settings.source_lang, target_lang=settings.target_lang
        )
        if session_id:
            state.id = session_id
    try:
        if params.get("source_lang"):
            state.source_lang = get_language(params["source_lang"]).code
        if params.get("target_lang"):
            state.target_lang = get_language(params["target_lang"]).code
    except UnknownLanguage as exc:
        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
        await ws.close(code=CLOSE_POLICY)
        return None
    glossary = params.get("glossary")
    if isinstance(glossary, dict) and glossary:
        state.glossaries[state.pair] = {
            str(k).strip(): str(v).strip() for k, v in glossary.items()
        }
    try:
        await app.store.save(state)
    except Exception:
        app.metrics.store_errors.inc()
        _LOG.exception("session store save failed", extra={"session_id": state.id})
    return state, pending_audio


def _vad_probs(vad: Any, frames: list[bytes]) -> list[float]:
    return [vad.speech_prob(f) for f in frames]


async def drain(state: AppState) -> None:
    """Graceful shutdown: take no new sessions or turns, let turns already
    queued or running finish (up to ``shutdown_grace_s``), then close every
    session with 1001. ``rvt serve`` runs this on SIGTERM *before* uvicorn
    starts closing connections; the lifespan runs it again (a no-op by then)."""
    state.draining = True
    state.ready = False
    deadline = time.monotonic() + state.settings.shutdown_grace_s
    while time.monotonic() < deadline and not all(c.idle for c in state.conversations):
        await asyncio.sleep(0.05)
    for conv in list(state.conversations):
        with contextlib.suppress(Exception):
            await conv.ws.close(code=CLOSE_GOING_AWAY, reason="server shutdown")


def create_app(
    settings: Settings | None = None,
    *,
    engines: Engines | None = None,
    store: SessionStore | None = None,
    llm: LLMProvider | None = None,
    tracer: trace.Tracer | None = None,
    warmup: bool = True,
) -> FastAPI:
    """``engines`` None: build the configured ones in the background at
    startup (the server is live but not ready until they're loaded)."""
    settings = settings or get_settings()
    if llm is None:
        from .engines.factory import make_llm

        try:
            llm = make_llm(settings)
        except Exception as exc:  # the LLM is optional
            _LOG.warning("no LLM provider", extra={"error": str(exc)})
            llm = None
    state = AppState(
        settings=settings,
        store=store or make_store(settings.redis_url, settings.session_ttl_s),
        metrics=Metrics(),
        tracer=tracer or make_tracer(settings.otel_exporter),
        llm=llm,
        engines=engines,
    )

    async def load_engines() -> None:
        try:
            if state.engines is None:
                from .engines.factory import build_engines

                state.engines = await asyncio.to_thread(build_engines, settings, llm)
            if warmup:
                langs = (settings.source_lang, settings.target_lang)
                await asyncio.to_thread(state.engines.warmup, langs)
            state.pipeline = Pipeline(
                state.engines, settings, state.metrics, state.tracer, llm
            )
            state.ready = True
            _LOG.info("engines ready")
        except Exception as exc:
            state.startup_error = f"{type(exc).__name__}: {exc}"
            _LOG.exception("engine startup failed")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not settings.api_key_set:
            _LOG.warning("RVT_API_KEYS is empty: the server accepts any client")
        loader = asyncio.create_task(load_engines())
        lag = asyncio.create_task(watch_loop_lag(state.metrics))
        try:
            yield
        finally:
            await drain(state)
            loader.cancel()
            lag.cancel()
            if state.pipeline:
                await state.pipeline.close()

    app = FastAPI(
        title="realtime-voice-translation", version=__version__, lifespan=lifespan
    )
    app.state.rvt = state
    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET"],
            allow_headers=["Authorization", "X-API-Key"],
        )

    static_dir = resources.files("rvt") / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    def _deny(request: Request) -> Response | None:
        if _authorized(settings, request.headers, request.query_params):
            return None
        return JSONResponse({"detail": "invalid or missing API key"}, status_code=401)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(str(static_dir / "index.html"))

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        # One snapshot: warm-up can finish during the store ping below, and the
        # body and the status code must agree.
        ready = state.ready
        body: dict[str, Any] = {
            "ready": ready,
            "draining": state.draining,
            "sessions": len(state.conversations),
            "max_sessions": settings.max_sessions,
        }
        if state.startup_error:
            body["error"] = state.startup_error
        try:
            await asyncio.wait_for(state.store.ping(), 2.0)
            body["store"] = "ok"
        except Exception as exc:
            # Sessions still work without the store (no resume, extractive
            # summaries only), so this is reported, not fatal.
            body["store"] = f"unavailable: {type(exc).__name__}"
        if state.engines is not None:
            body["engines"] = {
                "stt": getattr(state.engines.stt, "name", "?"),
                "mt": getattr(state.engines.mt, "name", "?"),
                "tts": getattr(state.engines.tts, "name", "?"),
            }
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        if not settings.metrics_public and (denied := _deny(request)):
            return denied
        return Response(state.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/languages")
    async def languages(request: Request) -> Any:
        if denied := _deny(request):
            return denied
        return [{"code": lang.code, "name": lang.name} for lang in LANGUAGES.values()]

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket) -> None:
        if not _authorized(settings, ws.headers, ws.query_params):
            # Accept first: a close before accept becomes an HTTP 403 and the
            # client never sees the reason.
            await ws.accept()
            await ws.close(code=CLOSE_POLICY, reason="invalid or missing API key")
            return
        await ws.accept()
        if not state.ready or state.draining:
            reason = "server draining" if state.draining else "server warming up"
            await ws.send_text(json.dumps({"type": "error", "message": reason}))
            await ws.close(code=CLOSE_TRY_AGAIN, reason=reason)
            return
        if len(state.conversations) >= settings.max_sessions:
            state.metrics.turns.labels("rejected_session").inc()
            await ws.send_text(json.dumps({"type": "error", "message": "server full"}))
            await ws.close(code=CLOSE_TRY_AGAIN, reason="server full")
            return
        opened = await _open_session(state, ws)
        if opened is None:
            return
        session, pending = opened
        conv = Conversation(state, ws, session)
        state.conversations.add(conv)
        state.metrics.sessions_active.inc()
        _LOG.info(
            "session opened",
            extra={"session_id": session.id, "pair": session.pair},
        )
        try:
            await conv.send_json(
                {
                    "type": "ready",
                    "session_id": session.id,
                    "source_lang": session.source_lang,
                    "target_lang": session.target_lang,
                    "input_sample_rate": SAMPLE_RATE,
                    "glossary": session.glossary(),
                }
            )
            if pending:
                await conv._on_audio(pending)
            await conv.run()
        except WebSocketDisconnect:
            pass
        finally:
            conv.closed = True
            state.conversations.discard(conv)
            state.metrics.sessions_active.dec()
            _LOG.info("session closed", extra={"session_id": session.id})

    return app
