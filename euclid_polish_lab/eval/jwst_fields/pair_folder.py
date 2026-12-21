"""The folder of a saved pair: reading a complete one, and writing one that is complete or absent."""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from euclid_polish.io.tolerant import read_json
from euclid_polish_lab.eval.real_tiles import pairs


def usable_manifest(directory: Path) -> dict[str, Any] | None:
    """The manifest of the saved pair in ``directory``, or None when the pair is absent or incomplete."""
    manifest = read_json(directory / "manifest.json")
    return manifest if manifest is not None and pairs.pair_is_usable(directory, manifest) else None


@contextlib.contextmanager
def new_pair_folder(identifier: str) -> Iterator[Path]:
    """A folder to write the pair ``identifier`` into; it takes its place when the block ends without an
    error, so a listing never shows half a pair."""
    root = pairs.pair_root()
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{identifier}.", dir=root))
    try:
        yield temporary
        os.replace(temporary, root / identifier)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
