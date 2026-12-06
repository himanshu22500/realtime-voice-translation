"""Benchmark results: every run writes one JSON file to ``benchmarks/results/``
with what was measured *and* where: hardware, OS, Python and library
versions, the git commit and the settings. The README's results table is
generated from these files (``rvt report``), never typed by hand."""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("benchmarks/results")
_PACKAGES = (
    "realtime-voice-translation",
    "mlx-whisper",
    "mlx",
    "faster-whisper",
    "ctranslate2",
    "piper-tts",
    "onnxruntime",
    "sacrebleu",
    "numpy",
)


def _sysctl(name: str) -> str:
    try:
        out = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "cpu_count": os.cpu_count(),
    }
    if platform.system() == "Darwin":
        info["cpu"] = _sysctl("machdep.cpu.brand_string")
        mem = _sysctl("hw.memsize")
        info["memory_gb"] = round(int(mem) / 2**30, 1) if mem.isdigit() else None
        info["os"] = f"macOS {platform.mac_ver()[0]}"
    else:
        info["cpu"] = platform.processor()
        try:
            pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            info["memory_gb"] = round(pages / 2**30, 1)
        except (ValueError, OSError):
            info["memory_gb"] = None
    return info


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        sha = out.stdout.strip()
        return f"{sha}-dirty" if sha and dirty.stdout.strip() else sha
    except (OSError, subprocess.SubprocessError):
        return ""


def system_load() -> dict[str, Any]:
    """How busy the machine was. Benchmarks on a shared machine are only
    comparable with this next to them."""
    load: dict[str, Any] = {}
    try:
        load["loadavg_1m"], load["loadavg_5m"], _ = (
            round(x, 2) for x in os.getloadavg()
        )
    except OSError:
        pass
    if platform.system() == "Darwin":
        swap = _sysctl("vm.swapusage")  # "total = 11264.00M  used = 10066.38M ..."
        if "used =" in swap:
            load["swap_used_mb"] = float(swap.split("used =")[1].split("M")[0])
        try:
            out = subprocess.run(
                ["memory_pressure"], capture_output=True, text=True, timeout=10
            ).stdout
            for line in out.splitlines():
                if "free percentage" in line:
                    load["memory_free_pct"] = int(line.rsplit(":", 1)[1].strip(" %"))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return load


def run_metadata(settings: Any = None, **extra: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware(),
        "system_load_at_start": system_load(),
        "versions": versions(),
        "git_commit": git_commit(),
    }
    if settings is not None:
        meta["settings"] = {
            k: str(v)
            for k, v in settings.model_dump().items()
            if k not in ("api_keys",)  # never write secrets into results
        }
    meta.update(extra)
    return meta


def write_result(
    kind: str, payload: dict[str, Any], *, name: str = "", directory: Path | None = None
) -> Path:
    """Write ``{"kind": ..., "meta": ..., **payload}`` to
    ``benchmarks/results/<kind>-<name or timestamp>.json``."""
    directory = directory or RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    path = directory / f"{kind}-{name or stamp}.json"
    body = {"kind": kind, **payload}
    if "command" not in body and Path(sys.argv[0]).name == "rvt":
        body["command"] = "rvt " + shlex.join(sys.argv[1:])  # how to reproduce
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False, default=str) + "\n")
    return path


def load_results(directory: Path | None = None) -> list[dict[str, Any]]:
    directory = directory or RESULTS_DIR
    out = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        data["_file"] = str(path)
        out.append(data)
    return out
