"""Where a file comes from: its stamp and the records about it."""

from __future__ import annotations

import contextlib
import glob
import os
import re
from typing import Any

from euclid_polish.config import Config
from euclid_polish.io.tolerant import read_json
from euclid_polish_lab.web.helpers.fits_inspect.headers import stamp_of
from euclid_polish_lab.web.helpers.fits_inspect.opening import (
    InspectError,
    gzip_primary_header,
    hdu_at,
    large_gzip,
    open_fits,
)
from euclid_polish_lab.web.helpers.paths import safe_relpath

_SIDECAR = re.compile(r"^([0-9a-f]{8})\.([a-z0-9_]+)\.json$")
_PROV_ID = re.compile(r"^[0-9a-f]{8}$")


def _same_file(record_path: Any, real: str, base_dirs: tuple[str, ...]) -> bool:
    if not isinstance(record_path, str) or not record_path:
        return False
    if os.path.isabs(record_path):
        return os.path.realpath(record_path) == real
    return any(os.path.realpath(os.path.join(base, record_path)) == real for base in base_dirs)


def _checkpoint_records() -> dict[str, dict[str, Any]]:
    """Model ids of the checkpoints (``<ckpt root>/[*/]*/provenance.json``)."""
    root = os.path.dirname(os.path.realpath(Config.DEFAULT_CHECKPOINT_DIR))
    out: dict[str, dict[str, Any]] = {}
    for pattern in ("*/provenance.json", "*/*/provenance.json"):
        for path in glob.glob(os.path.join(root, pattern)):
            record = read_json(path)
            if record and isinstance(record.get("id"), str):
                out.setdefault(record["id"], {"file": safe_relpath(path),
                                              "checkpoint": safe_relpath(os.path.dirname(path)),
                                              "kind": "checkpoint", "record": record})
    return out


def _lookup(pid: str, search_dirs: tuple[str, ...],
            checkpoints: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if not _PROV_ID.match(pid):
        return None
    for directory in search_dirs:
        for path in sorted(glob.glob(os.path.join(glob.escape(directory), f"{pid}.*.json"))):
            match = _SIDECAR.match(os.path.basename(path))
            record = read_json(path)
            if match and record is not None:
                return {"file": safe_relpath(path), "kind": match.group(2), "record": record}
    return checkpoints.get(pid)


def provenance(path: str) -> dict[str, Any]:
    """The file's stamp, the sidecars that describe it and its related records."""
    real = os.path.realpath(path)
    stamp = _stamp_of_file(real)
    sidecars = _sidecars_of(real, None if stamp is None else stamp.get("id"))
    return {
        "stamp": stamp, "sidecars": sidecars,
        "related": _related_records(stamp, sidecars, os.path.dirname(real)),
        "stale_sidecars": sum(not sidecar["current"] for sidecar in sidecars) if stamp else 0,
    }


def _stamp_of_file(path: str) -> dict[str, Any] | None:
    with contextlib.suppress(InspectError):
        if large_gzip(path):
            return stamp_of(gzip_primary_header(path))
        with open_fits(path) as hdul:
            return stamp_of(hdu_at(hdul, 0).header)
    return None


def _sidecars_of(path: str, stamp_id: str | None) -> list[dict[str, Any]]:
    """The records beside the file that name it: the one of its stamp, then earlier runs, newest first."""
    directory = os.path.dirname(path)
    base_dirs = (os.getcwd(), os.path.dirname(os.path.realpath(Config.DATA_DIR)))
    sidecars = []
    for sidecar in sorted(glob.glob(os.path.join(glob.escape(directory), "*.json"))):
        match = _SIDECAR.match(os.path.basename(sidecar))
        record = read_json(sidecar) if match else None
        if match is None or record is None:
            continue
        current = stamp_id is not None and record.get("id") == stamp_id
        if current or _same_file(record.get("path"), path, base_dirs):
            sidecars.append({
                "file": safe_relpath(sidecar), "id": match.group(1),
                "kind": match.group(2), "current": current, "record": record,
            })
    sidecars.sort(key=lambda sidecar: str(sidecar["record"].get("created_at", "")), reverse=True)
    sidecars.sort(key=lambda sidecar: not sidecar["current"])
    return sidecars


def _related_records(
    stamp: dict[str, Any] | None, sidecars: list[dict[str, Any]], directory: str,
) -> list[dict[str, Any]]:
    """The records of the run that wrote the file and of its parents, each once."""
    roles: dict[str, str] = {}
    for source in [stamp, *(sidecar["record"] for sidecar in sidecars[:1] if sidecar["current"])]:
        if source is None:
            continue
        if source.get("produced_by"):
            roles.setdefault(str(source["produced_by"]), "produced_by")
        for parent in source.get("parents") or []:
            roles.setdefault(str(parent), "parent")
    if not roles:
        return []
    search_dirs = (os.path.realpath(Config.PROV_DIR), directory)
    checkpoints = _checkpoint_records()
    missing = {"file": None, "kind": None, "record": None}
    return [{"role": role, "id": record_id, **(_lookup(record_id, search_dirs, checkpoints) or missing)}
            for record_id, role in roles.items()]
