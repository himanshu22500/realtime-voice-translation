# syntax=docker/dockerfile:1.7
#
# realtime-voice-translation server for Linux (x86_64 or arm64), CPU inference:
# faster-whisper STT, NLLB-200 on CTranslate2 (int8), Piper TTS, Silero VAD.
#
#   docker build -t rvt .
#   docker run --rm -p 8780:8780 -v rvt-data:/data rvt
#
# Models are not baked into the image: they download on first start into
# /data (Hugging Face cache + the Silero ONNX file), so mount a volume there.
# See docs/operations.md.

ARG PYTHON_VERSION=3.12

# --- builder: resolve and install the locked dependencies into /app/.venv ---- #
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first (cached until pyproject.toml / uv.lock change).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-dev --extra models --no-install-project

# Then the project itself, installed as a regular (non-editable) package.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra models --no-editable

# --- runtime: the virtualenv on a slim Python, no build tools, non-root ------ #
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

# libgomp1: OpenMP runtime used by the CPU inference libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ARG UID=10001
RUN groupadd --system --gid ${UID} rvt \
    && useradd --system --uid ${UID} --gid rvt --home-dir /home/rvt --create-home \
       --shell /usr/sbin/nologin rvt \
    && mkdir -p /data/hf /data/models \
    && chown -R rvt:rvt /data

COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/data/hf \
    RVT_HOST=0.0.0.0 \
    RVT_PORT=8780 \
    RVT_MODELS_DIR=/data/models \
    RVT_DATA_DIR=/data \
    RVT_VAD_ENGINE=silero \
    RVT_STT_ENGINE=faster-whisper \
    RVT_MT_ENGINE=nllb \
    RVT_TTS_ENGINE=piper \
    RVT_LOG_FORMAT=json

WORKDIR /app
USER rvt
VOLUME ["/data"]
EXPOSE 8780

# Liveness only: /healthz answers while models are still loading. Use /readyz
# for routing traffic (it returns 503 until the engines are warmed up).
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('RVT_PORT', '8780'), timeout=4)" || exit 1

STOPSIGNAL SIGTERM
ENTRYPOINT ["rvt"]
CMD ["serve"]
