"""The bounded disk cache of network outputs on real tiles.

``experiments/cache/<source>/<id>/<member>.npy`` beside a JSON sidecar that names the checkpoint and the
input it was made from. A retrained model or a re-cached tile makes an entry stale.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.ensemble_registry import member_fingerprint
from euclid_polish.eval.stored_models import locations, model_specs
from euclid_polish.io import atomic as atomic_files
from euclid_polish.io import disk
from euclid_polish.io.disk import MIN_FREE_BYTES

#: Upper bound on the cache over every tile (``.npy`` + sidecars).
BUDGET_BYTES = 4 * 1024 ** 3

#: Labels of trained models (``170·psnr``) — the only entries a purge judges.
_MEMBER_LABEL = re.compile(r"\d+·psnr")


def array_sha(array: np.ndarray) -> str:
    """Content hash of an LR input (float32, C order), the key of cached outputs."""
    data = np.ascontiguousarray(np.asarray(array, np.float32))
    digest = hashlib.sha256(str(data.shape).encode("utf-8"))
    digest.update(data.tobytes())
    return digest.hexdigest()[:16]


def purge_stale(base_dir: str | None = None) -> dict[str, Any]:
    """Delete member-SR cache entries their model can no longer reuse: made
    by another checkpoint than the model's current one (an archived model has
    none). Entries of milestones, which never change, are kept. ``base_dir``:
    the folder of the models (default the canonical one)."""
    base = base_dir or locations.ensemble_dir()
    root = locations.member_cache_root()
    freed = deleted = 0
    members: set[str] = set()
    current: dict[str, str | None] = {}
    for meta_path in sorted(root.rglob("*.json")) if root.is_dir() else []:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        label = str(meta.get("label", "")) if isinstance(meta, dict) else ""
        if not _MEMBER_LABEL.fullmatch(label):
            continue
        if label not in current:
            current[label] = member_fingerprint(
                os.path.join(base, model_specs.member_name(label)))
        recorded = meta.get("member_fingerprint")
        if recorded is not None and recorded == current[label]:
            continue
        for item in (meta_path.with_suffix(".npy"), meta_path):
            with contextlib.suppress(OSError):
                size = item.stat().st_size
                item.unlink()
                freed += size
                deleted += 1
        members.add(label)
    return {"bytes_freed": freed, "files_deleted": deleted, "members": sorted(members)}


class CacheBudget:
    """Byte budget over the whole member-SR cache, least recently used first.

    Scans the cache folder once (``*.npy`` + their ``.json`` sidecars, oldest
    mtime first); a cache hit touches the file (LRU), a write evicts the
    least recently used entries until the cache fits :data:`BUDGET_BYTES`
    again. :meth:`admits` refuses a write that is larger than the budget or
    would leave less than ``MIN_FREE_BYTES + BUDGET_BYTES`` free — the cache
    is an optimization and must stop well before the experiment outputs do.
    """

    def __init__(self, root: Path | None = None, *, budget: int | None = None,
                 min_free: int | None = None) -> None:
        self.root = Path(root) if root is not None else locations.member_cache_root()
        self.budget = int(BUDGET_BYTES if budget is None else budget)
        self.min_free = int((MIN_FREE_BYTES + self.budget) if min_free is None else min_free)
        self._files: dict[Path, int] = {}
        found = []
        if self.root.is_dir():
            for path in self.root.rglob("*.npy"):
                if path.name.startswith("."):
                    continue
                with contextlib.suppress(OSError):
                    found.append((path.stat().st_mtime_ns, str(path), path,
                                  self._size(path)))
        for _mtime, _name, path, size in sorted(found):
            self._files[path] = size
        self.total = sum(self._files.values())
        self.evicted = 0
        self.not_cached = 0

    @staticmethod
    def _size(path: Path) -> int:
        size = 0
        for item in (path, path.with_suffix(".json")):
            with contextlib.suppress(OSError):
                size += item.stat().st_size
        return size

    def admits(self, nbytes: int) -> bool:
        if nbytes > self.budget:
            return False
        return disk.free_bytes(self.root) - int(nbytes) >= self.min_free

    def used(self, path: Path) -> None:
        """A cache hit: mark ``path`` most recently used."""
        with contextlib.suppress(OSError):
            os.utime(path)
        if path in self._files:
            self._files[path] = self._files.pop(path)

    def added(self, path: Path) -> None:
        """A new cache entry: account for it, then evict down to the budget."""
        self.total -= self._files.pop(path, 0)
        size = self._size(path)
        self._files[path] = size
        self.total += size
        while self.total > self.budget:
            victim = next((item for item in self._files if item != path), None)
            if victim is None:
                break
            self.total -= self._files.pop(victim)
            for item in (victim, victim.with_suffix(".json")):
                with contextlib.suppress(OSError):
                    item.unlink()
            self.evicted += 1


class CachedTileMembers:
    """The network outputs of one tile (:class:`.prediction.MemberSource`),
    backed by the disk cache: an SR is reused while the checkpoint
    fingerprint and the tile's LR hash match, else computed with
    ``runner.predict`` and stored (when ``budget`` admits it; the SR stays in
    memory for the tile either way)."""

    def __init__(self, source: str, identifier: str, lr_e: np.ndarray, *, lr_sha: str,
                 runner: Any, fingerprints: Mapping[str, str | None],
                 on_compute: Callable[[str], None] | None = None,
                 budget: CacheBudget | None = None) -> None:
        self.directory = locations.member_cache_dir(source, identifier)
        self.lr = np.asarray(lr_e, np.float32)
        self.lr_sha = lr_sha
        self.runner = runner
        self.fingerprints = dict(fingerprints)
        self.on_compute = on_compute
        self.budget = budget
        self.memory: dict[str, np.ndarray] = {}
        self.computed: list[str] = []
        self.reused: list[str] = []
        self.not_cached: list[str] = []

    def _paths(self, label: str) -> tuple[Path, Path]:
        slug = model_specs.member_name(label)
        return self.directory / f"{slug}.npy", self.directory / f"{slug}.json"

    def cached(self, label: str) -> bool:
        array_path, meta_path = self._paths(label)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (array_path.is_file() and meta.get("lr_sha") == self.lr_sha
                and meta.get("member_fingerprint") == self.fingerprints.get(label)
                and self.fingerprints.get(label) is not None)

    def _store(self, label: str, value: np.ndarray) -> None:
        array_path, meta_path = self._paths(label)
        if self.budget is not None and not self.budget.admits(value.nbytes):
            self.not_cached.append(label)
            self.budget.not_cached += 1
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        with atomic_files.temporary_sibling(array_path, ".npy") as temporary:
            np.save(temporary, value)
            os.replace(temporary, array_path)
        meta_path.write_text(json.dumps({
            "label": label, "member_fingerprint": self.fingerprints.get(label),
            "lr_sha": self.lr_sha, "shape": [int(v) for v in value.shape],
            "created": datetime.now(UTC).isoformat(),
        }, indent=2) + "\n", encoding="utf-8")
        if self.budget is not None:
            self.budget.added(array_path)

    def get(self, label: str) -> np.ndarray:
        if label in self.memory:
            return self.memory[label]
        array_path, _meta_path = self._paths(label)
        if self.cached(label):
            value = np.load(array_path).astype(np.float32)
            if self.budget is not None:
                self.budget.used(array_path)
            self.reused.append(label)
        else:
            if self.on_compute is not None:
                self.on_compute(label)
            value = np.asarray(self.runner.predict(self.lr, label), np.float32)
            self._store(label, value)
            self.computed.append(label)
        self.memory[label] = value
        return value
