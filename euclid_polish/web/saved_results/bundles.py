"""The saved results on disk.

Each result is one folder, named by a hash of what was saved: a FITS file per tier and ``manifest.json``,
which names the files and holds their checksums. A folder whose manifest is missing, incomplete or of another
schema is not a result. The tiers have fixed names (``dirty`` for LR, ``sr``, ``hr``, ``jwst``), whatever the
viewer calls them in the collection that a result comes from.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import uuid
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config

SCHEMA_VERSION = 1
LOGICAL_TIER_ORDER = ("dirty", "sr", "hr", "jwst")
RESULT_ID = re.compile(r"^vr-[0-9a-f]{24}$")


class ViewerResultError(Exception):
    """A request about saved results that cannot be served; ``code`` is the HTTP status."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def results_root() -> Path:
    """The folder of the saved results, looked up at every call so that tests and jobs can set it.

    ``EUCLID_POLISH_RESULTS_DIR`` names the folder itself. Without it the results are inside the data folder.
    """
    explicit = os.environ.get("EUCLID_POLISH_RESULTS_DIR")
    if explicit:
        return Path(explicit).expanduser()
    data_root = os.environ.get("EUCLID_POLISH_DATA_DIR") or os.fspath(Config.DATA_DIR)
    return Path(data_root).expanduser() / "viewer_results"


# ------------------------------------------------------------------ files and checksums

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=64)
def _sha256_of_state(path: Path, _state: tuple[int, ...]) -> str:
    """The checksum of one state of a file; ``_state`` only tells the states apart."""
    return sha256(path)


def _has_checksum(path: Path, expected: str) -> bool:
    try:
        stat = path.stat()
        state = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        actual = _sha256_of_state(path.resolve(), state)
    except OSError as exc:
        raise ViewerResultError(404, "saved FITS panel is unavailable") from exc
    return hmac.compare_digest(actual, expected)


def bundle_file(directory: Path, filename: object) -> Path | None:
    """The path of a file that a manifest names, None when the name is not that of a file in the folder."""
    if not isinstance(filename, str) or not re.fullmatch(r"[a-z]+\.fits", filename):
        return None
    path = (directory / filename).resolve()
    return path if path.is_relative_to(directory.resolve()) else None


def write_json(path: Path, value: object) -> None:
    """Write a JSON file that other processes see either as it was or complete."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


# ------------------------------------------------------------------ manifests

def _is_complete_entry(directory: Path, logical: str, entry: object, *, verify_hashes: bool) -> bool:
    """Whether a manifest entry names a tier whose file is there."""
    if logical not in LOGICAL_TIER_ORDER or not isinstance(entry, dict):
        return False
    path = bundle_file(directory, entry.get("filename"))
    digest = entry.get("sha256")
    if path is None or not path.is_file():
        return False
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return False
    if not verify_hashes:
        return True
    try:
        return _has_checksum(path, digest)
    except ViewerResultError:
        return False


def load_manifest(directory: Path, *, expected_id: str, verify_hashes: bool = False) -> dict[str, Any] | None:
    """The manifest of a complete result directly under the root, else None."""
    try:
        root, resolved = results_root().resolve(), directory.resolve()
    except OSError:
        return None
    if directory.is_symlink() or resolved.parent != root:
        return None
    try:
        manifest = json.loads((resolved / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or manifest.get("complete") is not True:
        return None
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("id") != expected_id:
        return None
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return None
    complete = all(_is_complete_entry(resolved, logical, entry, verify_hashes=verify_hashes)
                   for logical, entry in files.items())
    return manifest if complete else None


def get_result(result_id: str) -> dict[str, Any]:
    """The manifest of a saved result."""
    manifest = None
    if RESULT_ID.fullmatch(result_id):
        manifest = load_manifest(results_root() / result_id, expected_id=result_id)
    if manifest is None:
        raise ViewerResultError(404, "saved viewer result not found")
    return manifest


# ------------------------------------------------------------------ one tier of a result

def result_file(manifest: Mapping[str, Any], logical: str) -> tuple[Path, Mapping[str, Any]]:
    """``(FITS file, manifest entry)`` of a tier, after a check of its checksum."""
    if logical not in LOGICAL_TIER_ORDER:
        raise ViewerResultError(400, "tier must be dirty, sr, hr, or jwst")
    entry = manifest.get("files", {}).get(logical)
    if not isinstance(entry, Mapping):
        raise ViewerResultError(404, f"saved result has no {logical} tier")
    path = bundle_file(results_root() / str(manifest["id"]), entry.get("filename"))
    if path is None or not path.is_file():
        raise ViewerResultError(404, "saved FITS panel is unavailable")
    digest = entry.get("sha256")
    if not isinstance(digest, str) or not _has_checksum(path, digest):
        raise ViewerResultError(409, "saved FITS checksum does not match its manifest")
    return path, entry


def recorded_shape(entry: Mapping[str, Any]) -> tuple[int, int, int]:
    """``(height, width, channels)`` of a tier by its manifest entry."""
    raw = entry.get("shape_hwc")
    if (not isinstance(raw, list) or len(raw) != 3
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in raw)):
        raise ViewerResultError(415, "saved FITS shape metadata is invalid")
    height, width, channels = raw
    return height, width, channels


def read_cube(path: Path, entry: Mapping[str, Any]) -> np.ndarray:
    """The pixels of a tier as ``(H, W, C)``, mapped from the file so that only the bands in use are read."""
    try:
        array = np.asarray(fits.getdata(path, memmap=True))
    except (OSError, ValueError) as exc:
        raise ViewerResultError(415, "saved FITS panel is unreadable") from exc
    if array.ndim == 2:
        cube = array[..., None]
    elif array.ndim == 3:
        cube = np.moveaxis(array, 0, -1)
    else:
        raise ViewerResultError(415, "saved FITS panel has an invalid shape")
    if list(cube.shape) != entry.get("shape_hwc"):
        raise ViewerResultError(415, "saved FITS shape disagrees with its manifest")
    return cube
