"""FLORES-200 (Meta, CC-BY-SA 4.0): 1012 devtest sentences from Wikinews,
Wikijunior and Wikivoyage, translated by professionals into 200 languages.
The same sentence id means the same sentence in every language, so a pair's
reference is just the other language's line."""

from __future__ import annotations

import random
import tarfile
from collections.abc import Callable
from pathlib import Path

from ..retry import retry_sync

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_LICENCE = "CC-BY-SA-4.0"
FLORES_DATASET = {
    "name": "FLORES-200 devtest",
    "licence": FLORES_LICENCE,
    "url": FLORES_URL,
}
DEFAULT_DIR = Path("data/flores200")
_ARCHIVE = "flores200_dataset.tar.gz"
_ROOT = "flores200_dataset"


def _download(url: str, dest: Path) -> None:
    import httpx

    part = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        with part.open("wb") as f:
            for chunk in resp.iter_bytes(1 << 20):
                f.write(chunk)
    part.rename(dest)


def ensure_flores(
    directory: Path = DEFAULT_DIR,
    *,
    url: str = FLORES_URL,
    download: Callable[[str, Path], None] = _download,
) -> Path:
    """The extracted ``flores200_dataset`` folder, downloading and unpacking
    the archive into ``directory`` the first time (with retries)."""
    root = directory / _ROOT
    if (root / "devtest").is_dir():
        return root
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / _ARCHIVE
    if not archive.exists():
        retry_sync(lambda: download(url, archive), attempts=4, base=2.0, what="flores")
    with tarfile.open(archive) as tar:
        # "data" filter: no absolute paths, no links out of the folder.
        tar.extractall(directory, filter="data")
    if not (root / "devtest").is_dir():
        raise FileNotFoundError(f"{archive} has no {_ROOT}/devtest folder")
    return root


def load_split(root: Path, code: str, split: str = "devtest") -> list[str]:
    """All sentences of one language (a FLORES-200 code like ``eng_Latn``)."""
    path = root / split / f"{code}.{split}"
    if not path.exists():
        raise FileNotFoundError(f"FLORES-200 has no {code!r} ({path})")
    return path.read_text(encoding="utf-8").rstrip("\n").split("\n")


def select_ids(total: int, n: int, seed: int) -> list[int]:
    """``n`` sentence ids out of ``total``, the same for a given seed, sorted.
    Every pair uses the same ids, so pairs are compared on the same content.
    One seeded permutation, cut at ``n``: a smaller subset is contained in a
    larger one, so a run can grow from n=100 to n=150 reusing what's done."""
    order = random.Random(seed).sample(range(total), total)
    return sorted(order[: min(n, total)])
