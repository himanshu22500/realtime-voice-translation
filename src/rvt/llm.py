"""LLM providers: glossary-aware translation, glossary repair, handover
summaries and the eval's judge.

The default runs the headless Claude Code CLI (``claude -p``) that's already
signed in on the machine, so nothing needs an API key. Model strings:

- ``claude-code:<model>``: the local CLI (default ``claude-code:claude-opus-5-5``).
- ``anthropic:<model>``: the Messages API over HTTP, only if
  ``ANTHROPIC_API_KEY`` is set. Optional; nothing requires it.

Every CLI call is locked down, because prompts carry what callers said:
no tools, no MCP servers, hooks off, no saved session, the task's own system
prompt, an empty working directory, and no API keys passed through (so a key
in the environment can't override the CLI's own sign-in).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

DEFAULT_MODEL = "claude-code:claude-opus-5-5"
_DROPPED_VARS = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)


class LLMError(RuntimeError):
    """The model call failed, timed out or returned nothing usable."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    structured: Any = None
    cost_usd: float = 0.0


class LLMProvider(Protocol):
    model: str

    async def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult: ...


def check_model(model: str) -> str:
    # Fable models are never used by this project (they burn plan limits).
    if "fable" in model.lower():
        raise ValueError(f"{model!r}: Fable models are not used here")
    return model


# --- Claude Code CLI ------------------------------------------------------------ #


def claude_binary(configured: str = "") -> str:
    configured = configured or os.environ.get("RVT_CLAUDE_BIN", "")
    if configured.strip():
        return configured.strip()
    return shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")


def build_args(
    binary: str, *, model: str, system: str, json_schema: dict | None
) -> list[str]:
    args = [
        binary,
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--settings",
        json.dumps({"disableAllHooks": True}),
        "--no-session-persistence",
        "--system-prompt",
        system,
    ]
    if json_schema is not None:
        args += ["--json-schema", json.dumps(json_schema)]
    return args


def parse_output(stdout: bytes, *, want_structured: bool) -> LLMResult:
    data: Any = None
    for line in reversed(stdout.decode(errors="replace").strip().splitlines()):
        try:
            data = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        raise LLMError("claude returned no JSON result")
    message = str(data.get("result") or "").strip()
    if data.get("is_error") or data.get("subtype") not in (None, "success"):
        detail = message.splitlines()[0][:200] if message else "unknown error"
        raise LLMError(f"claude error: {detail}")
    structured = data.get("structured_output")
    if want_structured and structured is None:
        raise LLMError("claude returned no structured output")
    try:
        cost = float(data.get("total_cost_usd") or 0.0)
    except (TypeError, ValueError):
        cost = 0.0
    return LLMResult(text=message, structured=structured, cost_usd=cost)


class ClaudeCodeProvider:
    def __init__(
        self, model: str = "claude-opus-5-5", *, binary: str = "", timeout: float = 120
    ) -> None:
        self.model = check_model(model)
        self.binary = binary
        self.timeout = timeout
        self.calls = 0

    async def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult:
        args = build_args(
            claude_binary(self.binary),
            model=self.model,
            system=system,
            json_schema=json_schema,
        )
        env = {k: v for k, v in os.environ.items() if k not in _DROPPED_VARS}
        # The prompt goes in as a file on stdin (never on the command line);
        # a file is all there the moment the process starts.
        with (
            tempfile.TemporaryDirectory(prefix="rvt-claude-") as workdir,
            tempfile.TemporaryFile() as stdin,
        ):
            stdin.write(prompt.encode())
            stdin.flush()
            stdin.seek(0)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdin=stdin,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=workdir,
                    env=env,
                )
            except FileNotFoundError as exc:
                raise LLMError(f"claude CLI not found at {args[0]}") from exc
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), self.timeout
                )
            except TimeoutError as exc:
                proc.kill()
                await proc.wait()
                raise LLMError(f"claude timed out after {self.timeout:.0f}s") from exc
        if not stdout.strip():
            lines = stderr.decode(errors="replace").strip().splitlines() or [
                "no output"
            ]
            raise LLMError(f"claude exited {proc.returncode}: {lines[-1][:200]}")
        self.calls += 1
        return parse_output(stdout, want_structured=json_schema is not None)


# --- Anthropic Messages API (optional) -------------------------------------------- #


class AnthropicAPIProvider:
    """Plain HTTP, no SDK. Structured output is asked for as a JSON reply."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 120,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = check_model(model)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise LLMError("anthropic: models need ANTHROPIC_API_KEY")
        self.timeout = timeout
        self.transport = transport

    async def complete(
        self, prompt: str, *, system: str, json_schema: dict | None = None
    ) -> LLMResult:
        if json_schema is not None:
            system += (
                "\n\nReply with only a JSON object matching this JSON schema, "
                f"no prose:\n{json.dumps(json_schema)}"
            )
        body = {
            "model": self.model,
            "max_tokens": 2048,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        async with httpx.AsyncClient(
            timeout=self.timeout, transport=self.transport
        ) as client:
            try:
                resp = await client.post(self.URL, json=body, headers=headers)
            except httpx.HTTPError as exc:
                raise LLMError(f"anthropic: {exc}") from exc
        if resp.status_code != 200:
            raise LLMError(f"anthropic: HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ).strip()
        structured = None
        if json_schema is not None:
            try:
                start, end = text.index("{"), text.rindex("}") + 1
                structured = json.loads(text[start:end])
            except ValueError as exc:
                raise LLMError("anthropic: reply was not JSON") from exc
        return LLMResult(text=text, structured=structured)


def make_provider(
    model: str = DEFAULT_MODEL, *, claude_bin: str = "", timeout: float = 120
) -> LLMProvider:
    kind, _, name = model.partition(":")
    if kind == "claude-code" and name:
        return ClaudeCodeProvider(name, binary=claude_bin, timeout=timeout)
    if kind == "anthropic" and name:
        return AnthropicAPIProvider(name, timeout=timeout)
    raise ValueError(
        f"unknown LLM model {model!r}: use claude-code:<model> or anthropic:<model>"
    )
