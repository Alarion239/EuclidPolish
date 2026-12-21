"""What System › Code and Storage show: the runtime, the free space and the disk usage.

Nothing is measured on a read: the disk usage of every data root comes from a
local job (one at a time), whose result is kept in memory and in a small JSON
file, so it survives a restart.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish.io.tolerant import read_json
from euclid_polish.sky.observation.noise import NOISE_MODEL
from euclid_polish_lab.eval.stored_models import locations, sr_cache
from euclid_polish_lab.io.disk import MIN_FREE_BYTES
from euclid_polish_lab.web import fasrc_fetcher
from euclid_polish_lab.web.jobs import REGISTRY

GIB = 1024 ** 3
#: Free space below which the data disk reads ``warn`` (also at ≥ 95 % used).
DISK_WARN_FREE_BYTES = 25 * GIB
#: Free space below which it reads ``bad``: under this the experiments'
#: member-SR cache stops writing (5 GiB floor + 4 GiB budget) and a new
#: experiment is close to being refused (507).
DISK_BAD_FREE_BYTES = 10 * GIB
DISK_WARN_USED_FRACTION = 0.95
#: A measured disk usage older than this reads ``stale`` (the UI offers a refresh).
DISK_USAGE_TTL_S = 6 * 3600.0
DISK_USAGE_JOB_KIND = "system-disk-usage"
DISK_USAGE_CACHE_PATH = os.path.expanduser("~/.euclid_polish/system_disk_usage.json")
#: The repository checkout (poster/, output/ live here).
REPO_ROOT = str(Path(__file__).resolve().parents[3])

_PACKAGES = ("flask", "werkzeug", "numpy", "scipy", "astropy", "tensorflow", "photutils")
_LOCK = threading.Lock()
_DISK_CACHE: dict[str, Any] | None = None
_RUNTIME: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# runtime
# ---------------------------------------------------------------------------

def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def node_version() -> str | None:
    """``node --version`` when Node is on the server's PATH, else ``None``."""
    node = shutil.which("node")
    if not node:
        return None
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True,
                             timeout=3, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (out.stdout or "").strip()
    return text or None


def runtime_info() -> dict[str, Any]:
    """Python / platform / packages / Node (computed once per process)."""
    global _RUNTIME
    with _LOCK:
        if _RUNTIME is not None:
            return _RUNTIME
    info = {
        "python": {"version": platform.python_version(),
                   "implementation": platform.python_implementation(),
                   "executable": sys.executable},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "platform": platform.platform(terse=True)},
        "packages": {name: _package_version(name) for name in _PACKAGES},
        "node": node_version(),
    }
    with _LOCK:
        _RUNTIME = info
    return info


# ---------------------------------------------------------------------------
# free space
# ---------------------------------------------------------------------------

def disk_level(free: int, total: int) -> str:
    """``ok | warn | bad | unknown`` for the data disk (see the thresholds)."""
    if total <= 0:
        return "unknown"
    if free < DISK_BAD_FREE_BYTES:
        return "bad"
    if free < DISK_WARN_FREE_BYTES or (total - free) / total >= DISK_WARN_USED_FRACTION:
        return "warn"
    return "ok"


def _existing(path: str) -> str:
    probe = Path(os.path.abspath(path))
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return str(probe)


def disk_payload(path: str | None = None) -> dict[str, Any]:
    """Free space of the file system holding ``path`` (default: the data dir)."""
    where = _existing(path or Config.DATA_DIR)
    try:
        usage = shutil.disk_usage(where)
        total, free = int(usage.total), int(usage.free)
    except OSError:
        total = free = 0
    return {
        "path": where, "total_bytes": total, "free_bytes": free,
        "used_bytes": max(0, total - free),
        "used_fraction": (total - free) / total if total > 0 else None,
        "level": disk_level(free, total),
        "warn_below_bytes": DISK_WARN_FREE_BYTES, "bad_below_bytes": DISK_BAD_FREE_BYTES,
        "warn_used_fraction": DISK_WARN_USED_FRACTION,
    }


# ---------------------------------------------------------------------------
# disk usage per data root (measured by a job)
# ---------------------------------------------------------------------------

def data_roots() -> list[dict[str, str]]:
    """Every root worth measuring: each directory under ``Config.DATA_DIR``,
    the checkpoints, the tracking store and the repo's ``poster/``/``output/``."""
    roots: list[dict[str, str]] = []
    data = os.path.abspath(Config.DATA_DIR)
    with contextlib.suppress(OSError):
        for entry in sorted(os.scandir(data), key=lambda e: e.name):
            if entry.is_dir(follow_symlinks=False):
                roots.append({"id": f"data/{entry.name}", "label": entry.name,
                              "path": entry.path, "group": "data"})
    ckpt = os.path.dirname(os.path.abspath(Config.DEFAULT_CHECKPOINT_DIR.rstrip("/"))) or "."
    for rid, label, path in (
        ("ckpt", "Checkpoints", ckpt),
        ("tracking", "Tracking", os.path.abspath(Config.TRACKING_DIR)),
        ("poster", "Poster", os.path.join(REPO_ROOT, "poster")),
        ("output", "Output", os.path.join(REPO_ROOT, "output")),
    ):
        roots.append({"id": rid, "label": label, "path": path, "group": "repo"})
    seen: set[str] = set()
    unique = []
    for root in roots:
        real = os.path.realpath(root["path"])
        if real in seen:
            continue
        seen.add(real)
        unique.append(root)
    return unique


def measure_tree(path: str, *, tick: Callable[[], None] | None = None) -> dict[str, Any]:
    """Apparent size and file count under ``path`` (symlinks not followed)."""
    if not os.path.isdir(path):
        return {"bytes": 0, "files": 0, "exists": False}
    total = files = seen = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            seen += 1
            if tick is not None and seen % 2000 == 0:
                tick()
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                    files += 1
            except OSError:
                continue
    return {"bytes": int(total), "files": int(files), "exists": True}


def _write_cache(payload: dict[str, Any]) -> None:
    directory = os.path.dirname(DISK_USAGE_CACHE_PATH)
    os.makedirs(directory, exist_ok=True)
    tmp = DISK_USAGE_CACHE_PATH + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle)
    os.replace(tmp, DISK_USAGE_CACHE_PATH)


def compute_disk_usage(progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """Measure every root (+ the experiments' outputs and member cache, and the
    FASRC fetch cache's pinned / evictable split), keep the result in memory
    and in :data:`DISK_USAGE_CACHE_PATH`."""
    global _DISK_CACHE
    roots = data_roots()
    extra = [
        {"id": "experiments/cache", "label": "Experiments · member-SR cache",
         "path": str(locations.member_cache_root())},
        {"id": "experiments/outputs", "label": "Experiments · model outputs",
         "path": str(locations.outputs_root())},
    ]
    items = []
    todo = [*roots, *extra]
    steps = len(todo) + 1
    for index, root in enumerate(todo):
        if progress is not None:
            progress(index, steps, root["label"])
        tick = (lambda i=index, r=root: progress(i, steps, r["label"])) if progress else None
        items.append({**root, **measure_tree(root["path"], tick=tick)})
    if progress is not None:
        progress(len(todo), steps, "FASRC fetch cache")
    fetch = fasrc_fetcher.cache_usage()
    for item in items:
        if os.path.realpath(item["path"]) == os.path.realpath(fetch["path"]):
            item.update(pinned_bytes=fetch["pinned_bytes"], evictable_bytes=fetch["evictable_bytes"])
    measured = [item for item in items if not item["id"].startswith("experiments/")]
    measured.sort(key=lambda item: item["bytes"], reverse=True)
    by_id = {item["id"]: item for item in items}
    payload = {
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"), "computed_ts": time.time(),
        "items": measured,
        "total_bytes": sum(item["bytes"] for item in measured),
        "experiments": {"cache_bytes": by_id["experiments/cache"]["bytes"],
                        "outputs_bytes": by_id["experiments/outputs"]["bytes"]},
        "fasrc_cache": fetch,
    }
    if progress is not None:
        progress(steps, steps, "done")
    with _LOCK:
        _DISK_CACHE = payload
    _write_cache(payload)
    return payload


def _read_disk_cache() -> dict[str, Any] | None:
    global _DISK_CACHE
    with _LOCK:
        if _DISK_CACHE is not None:
            return _DISK_CACHE
    payload = read_json(DISK_USAGE_CACHE_PATH)
    if payload is None:
        return None
    with _LOCK:
        _DISK_CACHE = payload
    return payload


def spawn_disk_usage_refresh() -> str:
    """Start the measuring job unless one already runs (its id either way)."""
    job, _started = REGISTRY.spawn_exclusive(
        "System: measure disk usage per data root",
        lambda cap: _summary(compute_disk_usage(progress=cap.tick)), kind=DISK_USAGE_JOB_KIND)
    return job.job_id


def _summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {"computed_at": payload.get("computed_at"), "roots": len(payload.get("items") or []),
            "total_bytes": payload.get("total_bytes")}


def disk_usage_status() -> dict[str, Any]:
    """The last measurement (never measures): items, age, ``stale``, job."""
    cache = _read_disk_cache() or {}
    refresh = REGISTRY.running(DISK_USAGE_JOB_KIND)
    computed_ts = cache.get("computed_ts")
    stale = not isinstance(computed_ts, (int, float)) or time.time() - computed_ts > DISK_USAGE_TTL_S
    return {
        "items": list(cache.get("items") or []),
        "computed_at": cache.get("computed_at"),
        "total_bytes": cache.get("total_bytes"),
        "stale": bool(stale),
        "ttl_s": DISK_USAGE_TTL_S,
        "refresh_job": refresh.job_id if refresh else None,
        "experiments": cache.get("experiments"),
        "fasrc_cache": cache.get("fasrc_cache"),
    }


def fetch_cache_payload(roots: dict[str, Any]) -> dict[str, Any]:
    """The FASRC fetch cache: its LRU budget (current) and the last measured
    split. ``pinned_bytes`` are the synced dataset mirrors, which the LRU never
    evicts; only ``evictable_bytes`` count against ``budget_bytes``."""
    fetch = roots.get("fasrc_cache") or {}
    return {
        "path": os.path.abspath(Config.FASRC_CACHE_DIR),
        "budget_bytes": int(Config.WebFetch.MAX_CACHE_BYTES),
        "total_bytes": fetch.get("total_bytes"),
        "pinned_bytes": fetch.get("pinned_bytes"),
        "evictable_bytes": fetch.get("evictable_bytes"),
        "pinned": list(fetch.get("pinned") or []),
        "measured_at": roots.get("computed_at") if fetch else None,
    }


def system_payload() -> dict[str, Any]:
    roots = disk_usage_status()
    measured = roots.get("experiments") or {}
    return {
        **runtime_info(),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "data_dir": os.path.abspath(Config.DATA_DIR),
        "noise_model": NOISE_MODEL,
        "disk": disk_payload(),
        "roots": roots,
        "experiments": {
            "cache_budget_bytes": sr_cache.BUDGET_BYTES,
            "min_free_bytes": MIN_FREE_BYTES,
            "cache_bytes": measured.get("cache_bytes"),
            "outputs_bytes": measured.get("outputs_bytes"),
            "measured_at": roots.get("computed_at"),
        },
        "fasrc_cache": fetch_cache_payload(roots),
    }
