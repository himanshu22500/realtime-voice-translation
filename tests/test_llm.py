from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest

from rvt import llm
from rvt.llm import (
    AnthropicAPIProvider,
    ClaudeCodeProvider,
    LLMError,
    build_args,
    claude_binary,
    make_provider,
    parse_output,
)

# A stand-in for the `claude` CLI: records how it was called, then answers
# according to FAKE_CLAUDE_MODE.
FAKE_CLAUDE = """\
#!{python}
import json, os, sys, time
record = {{
    "argv": sys.argv[1:],
    "stdin": sys.stdin.read(),
    "cwd": os.getcwd(),
    "cwd_files": os.listdir(os.getcwd()),
    "env": sorted(os.environ),
}}
with open(os.environ["FAKE_CLAUDE_RECORD"], "w") as f:
    json.dump(record, f)
mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
if mode == "sleep":
    time.sleep(30)
elif mode == "empty":
    sys.stderr.write("first line\\nboom: not signed in\\n")
    sys.exit(3)
elif mode == "error":
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": True,
                      "result": "Rate limited\\nmore"}}))
elif mode == "max_turns":
    print(json.dumps({{"type": "result", "subtype": "error_max_turns",
                      "is_error": False, "result": ""}}))
elif mode == "garbage":
    print("not json at all")
else:
    structured = {{"summary": "short"}} if "--json-schema" in sys.argv else None
    print("some log line")
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": False,
                      "result": "  the answer  ", "structured_output": structured,
                      "total_cost_usd": 0.0123}}))
"""


class FakeClaude:
    def __init__(self, path: Path, record: Path) -> None:
        self.path, self.record = path, record

    def __str__(self) -> str:
        return str(self.path)

    def read_record(self) -> dict:
        return json.loads(self.record.read_text())


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(FAKE_CLAUDE.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_CLAUDE_RECORD", str(record))

    return FakeClaude(path, record)


async def test_claude_code_call_is_locked_down(fake_claude, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    provider = ClaudeCodeProvider("claude-opus-5-5", binary=str(fake_claude))
    prompt = "Translate: my account number is 12345"
    result = await provider.complete(
        prompt, system="be brief", json_schema={"type": "object"}
    )
    assert result.text == "the answer"
    assert result.structured == {"summary": "short"}
    assert result.cost_usd == pytest.approx(0.0123)
    assert provider.calls == 1

    rec = fake_claude.read_record()
    argv = rec["argv"]
    assert argv[0] == "-p"
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv
    assert json.loads(argv[argv.index("--settings") + 1]) == {"disableAllHooks": True}
    assert "--no-session-persistence" in argv
    assert argv[argv.index("--system-prompt") + 1] == "be brief"
    assert json.loads(argv[argv.index("--json-schema") + 1]) == {"type": "object"}
    # The prompt goes on stdin, never on the command line.
    assert rec["stdin"] == prompt
    assert not any("12345" in a for a in argv)
    # An empty, throwaway working directory.
    assert rec["cwd_files"] == []
    assert Path(rec["cwd"]).name.startswith("rvt-claude-")
    assert Path(rec["cwd"]).resolve().parent == Path(tempfile.gettempdir()).resolve()
    assert not Path(rec["cwd"]).exists()
    # No keys or nested-session markers passed through.
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE"):
        assert var not in rec["env"]
    assert "FAKE_CLAUDE_RECORD" in rec["env"]


async def test_claude_code_binary_from_env(fake_claude, monkeypatch):
    monkeypatch.setenv("RVT_CLAUDE_BIN", str(fake_claude))
    result = await ClaudeCodeProvider().complete("hi", system="s")
    assert result.text == "the answer"
    assert result.structured is None
    assert "--json-schema" not in fake_claude.read_record()["argv"]


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("error", "claude error: Rate limited"),
        ("max_turns", "claude error: unknown error"),
        ("garbage", "no JSON result"),
        ("empty", "claude exited 3: boom: not signed in"),
    ],
)
async def test_claude_code_failures_raise_llm_error(
    fake_claude, monkeypatch, mode, message
):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    provider = ClaudeCodeProvider(binary=str(fake_claude))
    with pytest.raises(LLMError) as err:
        await provider.complete("hi", system="s")
    assert message in str(err.value)


async def test_claude_code_timeout(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "sleep")
    provider = ClaudeCodeProvider(binary=str(fake_claude), timeout=0.5)
    started = time.monotonic()
    with pytest.raises(LLMError, match="timed out"):
        await provider.complete("hi", system="s")
    assert time.monotonic() - started < 10


async def test_claude_code_missing_binary(tmp_path):
    provider = ClaudeCodeProvider(binary=str(tmp_path / "nope" / "claude"))
    with pytest.raises(LLMError, match="not found"):
        await provider.complete("hi", system="s")


async def test_default_binary_in_tests_is_missing():
    # conftest points RVT_CLAUDE_BIN at a path that doesn't exist.
    assert not Path(claude_binary()).exists()
    with pytest.raises(LLMError, match="not found"):
        await ClaudeCodeProvider().complete("hi", system="s")


def test_claude_binary_resolution(monkeypatch, tmp_path):
    assert claude_binary(" /x/claude ") == "/x/claude"
    monkeypatch.setenv("RVT_CLAUDE_BIN", "/env/claude")
    assert claude_binary() == "/env/claude"
    monkeypatch.delenv("RVT_CLAUDE_BIN")
    monkeypatch.setattr(llm.shutil, "which", lambda _: "/usr/bin/claude")
    assert claude_binary() == "/usr/bin/claude"
    monkeypatch.setattr(llm.shutil, "which", lambda _: None)
    assert claude_binary().endswith(os.path.join(".local", "bin", "claude"))


def test_build_args_without_schema():
    args = build_args("claude", model="m", system="sys", json_schema=None)
    assert "--json-schema" not in args
    assert args[-2:] == ["--system-prompt", "sys"]


def test_parse_output():
    out = b'noise\n{"result": "hi", "total_cost_usd": "bad"}\n'
    assert parse_output(out, want_structured=False) == llm.LLMResult("hi", None, 0.0)
    with pytest.raises(LLMError, match="no structured output"):
        parse_output(b'{"result": "hi"}', want_structured=True)
    with pytest.raises(LLMError, match="no JSON"):
        parse_output(b"[1, 2]", want_structured=False)


@pytest.mark.parametrize("model", ["claude-fable-5-2", "Claude-FABLE"])
def test_fable_rejected(model, monkeypatch):
    with pytest.raises(ValueError, match="Fable"):
        ClaudeCodeProvider(model)
    with pytest.raises(ValueError, match="Fable"):
        AnthropicAPIProvider(model, api_key="k")
    with pytest.raises(ValueError, match="Fable"):
        make_provider(f"claude-code:{model}")


# --- Anthropic Messages API --------------------------------------------------------- #


def _api(handler) -> AnthropicAPIProvider:
    return AnthropicAPIProvider(
        "claude-opus-5-5", api_key="k-test", transport=httpx.MockTransport(handler)
    )


async def test_anthropic_api_request_and_json_extraction():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "content": [
                    {"type": "text", "text": 'Here you go: {"summary": "ok"} '},
                    {"type": "tool_use", "id": "x"},
                ]
            },
        )

    result = await _api(handler).complete(
        "the prompt", system="sys", json_schema={"type": "object"}
    )
    assert result.structured == {"summary": "ok"}
    assert result.text.startswith("Here you go")
    assert seen["url"] == AnthropicAPIProvider.URL
    assert seen["headers"]["x-api-key"] == "k-test"
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["messages"] == [{"role": "user", "content": "the prompt"}]
    assert body["system"].startswith("sys") and "JSON schema" in body["system"]


async def test_anthropic_api_plain_text():
    def handler(request):
        return httpx.Response(200, json={"content": [{"type": "text", "text": " hi "}]})

    result = await _api(handler).complete("p", system="s")
    assert result.text == "hi" and result.structured is None
    assert "JSON schema" not in json.dumps(result.text)


async def test_anthropic_api_non_json_reply():
    def handler(request):
        return httpx.Response(200, json={"content": [{"type": "text", "text": "nope"}]})

    with pytest.raises(LLMError, match="not JSON"):
        await _api(handler).complete("p", system="s", json_schema={})


async def test_anthropic_api_http_error():
    def handler(request):
        return httpx.Response(529, text="overloaded")

    with pytest.raises(LLMError, match="HTTP 529: overloaded"):
        await _api(handler).complete("p", system="s")


async def test_anthropic_api_transport_error():
    def handler(request):
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(LLMError, match="anthropic: down"):
        await _api(handler).complete("p", system="s")


def test_anthropic_api_needs_a_key():
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicAPIProvider("claude-opus-5-5")


def test_make_provider(monkeypatch):
    p = make_provider("claude-code:claude-opus-5-5", claude_bin="/x", timeout=5)
    assert isinstance(p, ClaudeCodeProvider)
    assert (p.model, p.binary, p.timeout) == ("claude-opus-5-5", "/x", 5)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    a = make_provider("anthropic:claude-opus-5-5")
    assert isinstance(a, AnthropicAPIProvider) and a.api_key == "k"
    for bad in ("gpt-4", "claude-code:", "other:model"):
        with pytest.raises(ValueError, match="unknown LLM model"):
            make_provider(bad)
