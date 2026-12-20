"""The saved results on disk: one folder per result, holding its FITS files and a manifest that names them."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config

SCHEMA_VERSION = 1
LOGICAL_TIER_ORDER = ("dirty", "sr", "hr", "jwst")
RESULT_ID = re.compile(r"^vr-[0-9a-f]{24}$")
_SHA_CACHE_MAX = 64
_SHA_CACHE: OrderedDict[tuple[str, int, int, int, int, int], str] = OrderedDict()


class ViewerResultError(Exception):
    """A client-visible saved-result validation or rendering error."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = int(code)



def results_root() -> Path:
    """Resolve the output root at call time so tests and live jobs can retarget it.

    ``EUCLID_POLISH_RESULTS_DIR`` is an explicit final-root override.  Without
    it, the current data-root environment (which may have changed since Config
    was imported) wins, followed by ``Config.DATA_DIR``.
    """
    explicit = os.environ.get("EUCLID_POLISH_RESULTS_DIR")
    if explicit:
        return Path(explicit).expanduser()
    data_root = os.environ.get("EUCLID_POLISH_DATA_DIR") or os.fspath(Config.DATA_DIR)
    return Path(data_root).expanduser() / "viewer_results"



def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



def _cached_sha256(path: Path) -> str:
    """Hash a FITS file once per stable stat identity."""
    try:
        stat = path.stat()
    except OSError as exc:
        raise ViewerResultError(404, "saved FITS panel is unavailable") from exc
    key = (
        os.fspath(path.resolve()),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    cached = _SHA_CACHE.get(key)
    if cached is not None:
        _SHA_CACHE.move_to_end(key)
        return cached
    try:
        digest = sha256(path)
    except OSError as exc:
        raise ViewerResultError(404, "saved FITS panel is unavailable") from exc
    _SHA_CACHE[key] = digest
    if len(_SHA_CACHE) > _SHA_CACHE_MAX:
        _SHA_CACHE.popitem(last=False)
    return digest



def bundle_file(directory: Path, filename: Any) -> Path | None:
    if not isinstance(filename, str) or not re.fullmatch(r"[a-z]+\.fits", filename):
        return None
    candidate = (directory / filename).resolve()
    try:
        candidate.relative_to(directory.resolve())
    except ValueError:
        return None
    return candidate



def load_manifest(
    directory: Path,
    *,
    expected_id: str,
    verify_hashes: bool = False,
) -> dict[str, Any] | None:
    try:
        root = results_root().resolve()
        resolved_directory = directory.resolve()
    except OSError:
        return None
    if directory.is_symlink() or resolved_directory.parent != root:
        return None
    try:
        manifest = json.loads((resolved_directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or manifest.get("complete") is not True:
        return None
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("id") != expected_id:
        return None
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return None
    for logical, entry in files.items():
        if logical not in LOGICAL_TIER_ORDER or not isinstance(entry, dict):
            return None
        path = bundle_file(resolved_directory, entry.get("filename"))
        digest = entry.get("sha256")
        if path is None or not path.is_file() or not isinstance(digest, str):
            return None
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            return None
        if verify_hashes:
            try:
                actual = _cached_sha256(path)
            except ViewerResultError:
                return None
            if not hmac.compare_digest(actual, digest):
                return None
    return manifest



def get_result(result_id: str) -> dict[str, Any]:
    if not RESULT_ID.fullmatch(result_id):
        raise ViewerResultError(404, "saved viewer result not found")
    manifest = load_manifest(results_root() / result_id, expected_id=result_id)
    if manifest is None:
        raise ViewerResultError(404, "saved viewer result not found")
    return manifest



def result_file(manifest: Mapping[str, Any], logical: str) -> tuple[Path, Mapping[str, Any]]:
    if logical not in LOGICAL_TIER_ORDER:
        raise ViewerResultError(400, "tier must be dirty, sr, hr, or jwst")
    entry = manifest.get("files", {}).get(logical)
    if not isinstance(entry, Mapping):
        raise ViewerResultError(404, f"saved result has no {logical} tier")
    directory = results_root() / str(manifest["id"])
    path = bundle_file(directory, entry.get("filename"))
    if path is None or not path.is_file():
        raise ViewerResultError(404, "saved FITS panel is unavailable")
    expected_digest = entry.get("sha256")
    if not isinstance(expected_digest, str) or not hmac.compare_digest(
        _cached_sha256(path), expected_digest,
    ):
        raise ViewerResultError(409, "saved FITS checksum does not match its manifest")
    return path, entry



def recorded_shape(entry: Mapping[str, Any]) -> tuple[int, int, int]:
    raw = entry.get("shape_hwc")
    if (
        not isinstance(raw, list)
        or len(raw) != 3
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in raw)
    ):
        raise ViewerResultError(415, "saved FITS shape metadata is invalid")
    height, width, channels = raw
    return height, width, channels



def read_cube(path: Path, entry: Mapping[str, Any]) -> np.ndarray:
    try:
        # These bundles are written by this module as unscaled float32 primary
        # arrays, so a read-only memmap avoids retaining the entire FITS cube
        # while the grid renderer samples the one or two requested planes.
        data = fits.getdata(path, memmap=True)
    except (OSError, ValueError) as exc:
        raise ViewerResultError(415, "saved FITS panel is unreadable") from exc
    array = np.asarray(data)
    if array.ndim == 2:
        cube = array[..., None]
    elif array.ndim == 3:
        cube = np.moveaxis(array, 0, -1)
    else:
        raise ViewerResultError(415, "saved FITS panel has an invalid shape")
    expected = entry.get("shape_hwc")
    if not isinstance(expected, list) or list(cube.shape) != expected:
        raise ViewerResultError(415, "saved FITS shape disagrees with its manifest")
    return cube



def write_json(path: Path, value: Any) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise

