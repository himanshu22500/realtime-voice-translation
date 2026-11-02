from __future__ import annotations

import os

import pytest

from rvt.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    """No test may reach the real signed-in `claude` CLI, an API key, or the
    developer's `.env` / RVT_* settings."""
    for key in list(os.environ):
        if key.startswith("RVT_") or key.startswith("ANTHROPIC_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RVT_CLAUDE_BIN", str(tmp_path / "no-such-claude"))
    # Settings read `.env` from the working directory: make it an empty one.
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
