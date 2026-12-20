"""Where a file comes from: its stamp and the records about it."""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
from typing import Any

from euclid_polish.config import Config
from euclid_polish.web.helpers.fits_inspect.headers import stamp_of
from euclid_polish.web.helpers.fits_inspect.opening import (
    InspectError,
    gzip_primary_header,
    hdu_at,
    large_gzip,
    open_fits,
)
from euclid_polish.web.helpers.paths import _safe_relpath

_SIDECAR = re.compile(r"^([0-9a-f]{8})\.([a-z0-9_]+)\.json$")
_PROV_ID = re.compile(r"^[0-9a-f]{8}$")


def _load_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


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
            record = _load_json(path)
            if record and isinstance(record.get("id"), str):
                out.setdefault(record["id"], {"file": _safe_relpath(path),
                                              "checkpoint": _safe_relpath(os.path.dirname(path)),
                                              "kind": "checkpoint", "record": record})
    return out


def _lookup(pid: str, search_dirs: tuple[str, ...],
            checkpoints: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if not _PROV_ID.match(pid):
        return None
    for directory in search_dirs:
        for path in sorted(glob.glob(os.path.join(glob.escape(directory), f"{pid}.*.json"))):
            match = _SIDECAR.match(os.path.basename(path))
            record = _load_json(path)
            if match and record is not None:
                return {"file": _safe_relpath(path), "kind": match.group(2), "record": record}
    return checkpoints.get(pid)


def provenance(path: str) -> dict[str, Any]:
    """The file's stamp, the sidecars that describe it and its related records."""
    real = os.path.realpath(path)
    directory = os.path.dirname(real)
    stamp = None
    with contextlib.suppress(InspectError):
        if large_gzip(real):
            stamp = stamp_of(gzip_primary_header(real))
        else:
            with open_fits(real) as hdul:
                stamp = stamp_of(hdu_at(hdul, 0).header)
    base_dirs = (os.getcwd(), os.fspath(os.path.dirname(os.path.realpath(Config.DATA_DIR))))
    sidecars = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        names = []
    for name in names:
        match = _SIDECAR.match(name)
        if not match:
            continue
        record = _load_json(os.path.join(directory, name))
        if record is None:
            continue
        is_self = stamp is not None and record.get("id") == stamp.get("id")
        if not is_self and not _same_file(record.get("path"), real, base_dirs):
            continue
        sidecars.append({
            "file": _safe_relpath(os.path.join(directory, name)), "id": match.group(1),
            "kind": match.group(2), "current": bool(is_self), "record": record,
        })
    # The current record first, then earlier runs newest first.
    sidecars.sort(key=lambda s: str(s["record"].get("created_at", "")), reverse=True)
    sidecars.sort(key=lambda s: not s["current"])
    current = next((s for s in sidecars if s["current"]), None)
    wanted: list[tuple[str, str]] = []
    if stamp is not None:
        if stamp.get("produced_by"):
            wanted.append(("produced_by", stamp["produced_by"]))
        wanted.extend(("parent", p) for p in stamp.get("parents") or [])
    if current is not None:
        rec = current["record"]
        if rec.get("produced_by"):
            wanted.append(("produced_by", str(rec["produced_by"])))
        wanted.extend(("parent", str(p)) for p in rec.get("parents") or [])
    related = []
    seen: set[str] = set()
    search_dirs = (os.path.realpath(Config.PROV_DIR), directory)
    checkpoints: dict[str, dict[str, Any]] | None = None
    for role, pid in wanted:
        if pid in seen:
            continue
        seen.add(pid)
        if checkpoints is None:
            checkpoints = _checkpoint_records()
        found = _lookup(pid, search_dirs, checkpoints)
        related.append({"role": role, "id": pid, **(found or {"file": None, "kind": None, "record": None})})
    return {"stamp": stamp, "sidecars": sidecars, "related": related,
            "stale_sidecars": sum(1 for s in sidecars if not s["current"]) if stamp else 0}
