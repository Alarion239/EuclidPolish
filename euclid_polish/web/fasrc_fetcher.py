"""
Pull-on-demand file fetcher for the FASRC remote tree.

Several UI tabs need to read FITS files that live on FASRC netscratch,
not locally. We rsync them through the existing SSH ControlMaster into
``data/_fasrc_cache/`` and route subsequent inspector views through the
cached path.

Safeguards (informed by FASRC's documented best practices — see
https://docs.rc.fas.harvard.edu/kb/transferring-data-on-the-cluster/,
https://docs.rc.fas.harvard.edu/kb/rsync/, https://docs.rc.fas.harvard.edu/kb/faq/):

  * **Size cap** (default 50 MB) — anything bigger is refused with an
    explanation. Big-file transfer should go through Globus or a
    compute-node-mediated batch script, not a login-node rsync.
  * **Cache-first**: the same file pulled within ``cache_ttl`` (default
    5 min) is served from disk without re-rsync-ing.
  * **Single-flight**: a per-path lock prevents concurrent pulls of the
    same file from competing for SSH.
  * **LRU eviction**: when the evictable part of the cache exceeds
    ``max_cache_bytes`` (default 4 GB) we delete the oldest evictable
    files. The dataset mirrors a sync writes here (:func:`pinned_mirrors`:
    the synthetic records, the star catalog) are pinned: never evicted
    and not counted against the cap. An in-memory size index (one walk
    per process to build) keeps a pull under the cap from walking the
    cache; an eviction walks it once.
  * **Allowed roots**: pulls are restricted to known data dirs on the
    remote (``data_dir``, ``ckpt_dir``, ``repo_path/logs``). Anything
    else is refused (``FetchResult(ok=False)``; the remote file browser
    answers 403).

The web layer NEVER polls this in the background — every call is user-
initiated by clicking a thumbnail or a "fetch from FASRC" button.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import subprocess
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from euclid_polish.config import Config
from euclid_polish.io.fasrc_cache import local_path_for as _local_path_for
from euclid_polish.io.fasrc_cache import records_remote_dir
from euclid_polish.web import fasrc_config
from euclid_polish.web.remote import STATE, SSHError

# ---------------------------------------------------------------------------
# Safety: which remote paths are reachable
# ---------------------------------------------------------------------------

def allowed_remote_roots() -> list[str]:
    """Real prefixes a fetched path must live under on the remote.

    Computed from the persisted FASRC config so a user changing
    ``data_dir`` / ``ckpt_dir`` / ``repo_path`` doesn't strand the
    fetcher.
    """
    cfg = fasrc_config.load()
    roots = []
    for p in (cfg.data_dir, cfg.ckpt_dir,
              os.path.join(cfg.repo_path, "logs")):
        if p:
            # The remote path is just a string here — we have no way to
            # resolve symlinks remotely cheaply, so we treat the
            # user-configured path as canonical. Anything not under one
            # of these prefixes is rejected.
            roots.append(p.rstrip("/"))
    return roots


def is_allowed_remote_path(remote_path: str) -> bool:
    """True iff ``remote_path`` is under one of :func:`allowed_remote_roots`."""
    if not remote_path or ".." in remote_path.split("/"):
        return False
    rp = remote_path.rstrip("/")
    return any(rp == root or rp.startswith(root + "/") for root in allowed_remote_roots())


# ---------------------------------------------------------------------------
# Pinned dataset mirrors
# ---------------------------------------------------------------------------

def stars_catalog_remote_path() -> str:
    """The remote star catalog the FASRC-side brightest-N query writes."""
    return f"{fasrc_config.load().data_dir}/euclid_stars/{Config.CATALOG_FILE}"


#: The dataset mirrors a sync writes into the cache, ``(id, label, remote
#: path)``. The scores of the models and the console read them in place, so
#: the LRU must never evict them. A directory pins its subtree only:
#: a sibling such as ``records_v2_local_backup_*`` stays evictable.
_PINNED_MIRRORS = (
    ("records", "Synthetic records", records_remote_dir),
    ("stars-catalog", "Star catalogue", stars_catalog_remote_path),
)


def pinned_mirrors() -> list[dict[str, str]]:
    """``[{id, label, path}]``: the local mirrors the LRU never evicts."""
    return [{"id": pin_id, "label": label, "path": _local_path_for(remote())}
            for pin_id, label, remote in _PINNED_MIRRORS]


def _pinned_paths() -> tuple[str, ...]:
    return tuple(_local_path_for(remote()) for _id, _label, remote in _PINNED_MIRRORS)


def _under(path: str, pin: str) -> bool:
    return path == pin or path.startswith(pin + os.sep)


def is_pinned(local_path: str, pins: Iterable[str] | None = None) -> bool:
    """True iff the cache path ``local_path`` is, or lies under, a pinned mirror."""
    real = os.path.realpath(local_path)
    return any(_under(real, pin) for pin in (_pinned_paths() if pins is None else pins))


# ---------------------------------------------------------------------------
# Single-flight locks per path
# ---------------------------------------------------------------------------

_LOCKS_REGISTRY: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: str) -> threading.Lock:
    """Return a process-global lock for ``path`` (one lock per path)."""
    with _LOCKS_GUARD:
        lock = _LOCKS_REGISTRY.get(path)
        if lock is None:
            lock = threading.Lock()
            _LOCKS_REGISTRY[path] = lock
        return lock


@dataclass(frozen=True)
class FetchResult:
    """Outcome of one ``fetch_one_file`` call.

    Attributes
    ----------
    ok
        True iff the cached local path exists and was either fresh or
        successfully refreshed.
    local_path
        Where on disk the cached copy lives (always inside
        ``Config.FASRC_CACHE_DIR``). Valid only when ``ok=True``.
    from_cache
        True if the request was satisfied without touching SSH.
    error
        Human-readable failure cause when ``ok=False``.
    size_bytes
        Size of the cached file (when known).
    """

    ok:           bool
    local_path:   str | None = None
    from_cache:   bool          = False
    error:        str | None = None
    size_bytes:   int | None = None


# ---------------------------------------------------------------------------
# Cache maintenance
# ---------------------------------------------------------------------------

#: ``path → (size, mtime)`` of every file in the cache: built by one walk on
#: first use, then kept current by the pulls and evictions below, so a pull
#: under the cap walks nothing. ``_INDEX_ROOT`` is the cache root it describes
#: (a re-pointed ``Config.FASRC_CACHE_DIR`` rebuilds it).
_INDEX: dict[str, tuple[int, float]] = {}
_INDEX_ROOT: str | None = None
_INDEX_LOCK = threading.Lock()


def _cache_root() -> str:
    return os.path.realpath(Config.FASRC_CACHE_DIR)


def _cache_files(root: str | None = None) -> list[tuple[str, int, float]]:
    """List ``(path, size, mtime)`` for every file under the cache (one walk)."""
    root = _cache_root() if root is None else root
    out = []
    if not os.path.isdir(root):
        return out
    for dirpath, _dirs, files in os.walk(root):
        for fname in files:
            full = os.path.join(dirpath, fname)
            try:
                st = os.stat(full)
            except OSError:
                continue
            out.append((full, int(st.st_size), float(st.st_mtime)))
    return out


def reset_cache_index() -> None:
    """Forget the size index; the next pull rebuilds it with one walk."""
    global _INDEX_ROOT
    with _INDEX_LOCK:
        _INDEX.clear()
        _INDEX_ROOT = None


def _rebuild_index_locked() -> dict[str, tuple[int, float]]:
    """Re-read the index from disk (one walk). Caller holds ``_INDEX_LOCK``."""
    global _INDEX_ROOT
    root = _cache_root()
    _INDEX.clear()
    _INDEX.update((path, (size, mtime)) for path, size, mtime in _cache_files(root))
    _INDEX_ROOT = root
    return _INDEX


def _index_locked() -> dict[str, tuple[int, float]]:
    """The index of the current cache root. Caller holds ``_INDEX_LOCK``."""
    if _cache_root() != _INDEX_ROOT:
        return _rebuild_index_locked()
    return _INDEX


def _record_locked(path: str) -> None:
    """Re-stat one file into the index. Caller holds ``_INDEX_LOCK``."""
    try:
        st = os.stat(path)
    except OSError:
        _INDEX.pop(path, None)
        return
    _INDEX[path] = (int(st.st_size), float(st.st_mtime))


def _split_bytes(index: dict[str, tuple[int, float]], pins: Iterable[str]) -> tuple[int, int]:
    """``(pinned, evictable)`` bytes of ``index`` (no file system access)."""
    pinned = evictable = 0
    for path, (size, _mtime) in index.items():
        if any(_under(path, pin) for pin in pins):
            pinned += size
        else:
            evictable += size
    return pinned, evictable


def _indexed_usage() -> tuple[int, int]:
    """``(pinned, evictable)`` bytes per the size index (walks only when cold)."""
    pins = _pinned_paths()
    with _INDEX_LOCK:
        return _split_bytes(_index_locked(), pins)


def cache_size_bytes() -> int:
    """Total bytes in the cache, pinned mirrors included (a fresh walk)."""
    return sum(s for _p, s, _t in _cache_files())


def cache_usage() -> dict[str, Any]:
    """Measure the cache (one walk, which also refreshes the size index).

    ``{path, budget_bytes, total_bytes, pinned_bytes, evictable_bytes, files,
    pinned: [{id, label, path, bytes, files}]}``; only ``evictable_bytes``
    counts against ``budget_bytes`` (``Config.WebFetch.MAX_CACHE_BYTES``).
    """
    mirrors = pinned_mirrors()
    with _INDEX_LOCK:
        index = dict(_rebuild_index_locked())
    totals = {mirror["id"]: [0, 0] for mirror in mirrors}
    evictable = 0
    for path, (size, _mtime) in index.items():
        owner = next((m["id"] for m in mirrors if _under(path, m["path"])), None)
        if owner is None:
            evictable += size
        else:
            totals[owner][0] += size
            totals[owner][1] += 1
    pinned = sum(nbytes for nbytes, _files in totals.values())
    return {
        "path": _cache_root(),
        "budget_bytes": int(Config.WebFetch.MAX_CACHE_BYTES),
        "total_bytes": pinned + evictable,
        "pinned_bytes": pinned,
        "evictable_bytes": evictable,
        "files": len(index),
        "pinned": [{**m, "bytes": totals[m["id"]][0], "files": totals[m["id"]][1]}
                   for m in mirrors],
    }


def _evict_lru_until_under(limit: int, protect: set | None = None, *, rescan: bool = True) -> int:
    """Delete the oldest evictable files until their total is ≤ ``limit``.
    Returns bytes freed.

    Pinned mirrors (:func:`pinned_mirrors`) are never deleted and do not
    count toward ``limit``. The size index is first re-read from disk (one
    walk), so a file added or removed behind the fetcher's back cannot make
    it delete the wrong files; it stays current afterwards. ``rescan=False``
    skips that walk when the caller has just built the index from disk.

    ``protect`` is a set of paths that must never be evicted — pass the
    file a fetch just pulled so the eviction can't delete the very file the
    caller is about to read. A protected file still counts toward the total,
    so if it alone exceeds ``limit`` the cache stays over budget.
    """
    protect = {os.path.realpath(p) for p in (protect or ())}
    pins = _pinned_paths()
    freed = 0
    with _INDEX_LOCK:
        index = _rebuild_index_locked() if rescan else _index_locked()
        items = sorted(((path, size, mtime) for path, (size, mtime) in index.items()
                        if not any(_under(path, pin) for pin in pins)),
                       key=lambda item: item[2])    # oldest first
        total = sum(size for _p, size, _t in items)
        for path, size, _t in items:
            if total <= limit:
                break
            if path in protect:
                continue
            try:
                os.remove(path)
            except FileNotFoundError:
                pass                     # already gone: it takes no space either
            except OSError:
                continue
            else:
                freed += size
            index.pop(path, None)
            total -= size
    return freed


# ---------------------------------------------------------------------------
# The fetcher
# ---------------------------------------------------------------------------

def _remote_size_bytes(remote_path: str) -> tuple[bool, int | None, str | None]:
    """``(found, size, what went wrong)`` of a file on the cluster."""
    if STATE.ssh is None or not STATE.ssh.is_connected():
        return False, None, "ssh not connected"
    try:
        rc, out, err = STATE.ssh.run(f"stat -c %s {shlex.quote(remote_path)}", timeout=10)
    except (SSHError, OSError, subprocess.SubprocessError) as e:
        return False, None, f"{type(e).__name__}: {e}"
    if rc != 0:
        return False, None, (err.strip() or "file not found on remote")
    try:
        return True, int(out.strip()), None
    except ValueError:
        return False, None, f"unparseable stat output: {out!r}"


def fetch_one_file(
    remote_path: str,
    *,
    max_bytes: int = Config.WebFetch.MAX_PULL_BYTES,
    cache_ttl: int = Config.WebFetch.CACHE_TTL_SECONDS,
    force: bool = False,
    protect_paths: set[str] | None = None,
) -> FetchResult:
    """Copy one file from the cluster into the cache; a failure is in the result, never an exception.

    A copy younger than ``cache_ttl`` is returned as it is, unless ``force`` asks for the present one
    (rsync sends only what changed). A file over ``max_bytes`` is refused. ``protect_paths`` are files in
    the cache that must not be removed to make room, for a copy of several files that belong together.

    Files come one at a time, because the login nodes are not for parallel transfers.
    """
    if not is_allowed_remote_path(remote_path):
        return FetchResult(ok=False, error=f"path not under allowed FASRC roots: {remote_path}")
    local = _local_path_for(remote_path)
    if not force and (cached := _fresh_copy(local, cache_ttl)):
        return cached
    found, remote_size, error = _remote_size_bytes(remote_path)
    if not found:
        return FetchResult(ok=False, error=error)
    if remote_size is not None and remote_size > max_bytes:
        return FetchResult(ok=False, size_bytes=remote_size, error=(
            f"file is {remote_size / 1e6:.0f} MB — over the {max_bytes // (1024 * 1024)} MB pull cap. "
            "Use Globus or a compute-node-mediated transfer for large files."))
    with _lock_for(remote_path):
        # Another thread can have copied it during the wait for the lock.
        if not force and (cached := _fresh_copy(local, cache_ttl)):
            return cached
        error = _pull(remote_path, local)
        if error is not None:
            return FetchResult(ok=False, error=error)
        _make_room(local, protect_paths or set())
        with contextlib.suppress(OSError):
            remote_size = os.path.getsize(local)
        return FetchResult(ok=True, local_path=local, size_bytes=remote_size)


def _fresh_copy(local: str, cache_ttl: int) -> FetchResult | None:
    """The file in the cache, if it was copied less than ``cache_ttl`` seconds ago."""
    try:
        stat = os.stat(local)
    except OSError:
        return None
    if not os.path.isfile(local) or time.time() - stat.st_mtime >= cache_ttl:
        return None
    return FetchResult(ok=True, local_path=local, from_cache=True, size_bytes=stat.st_size)


def _pull(remote_path: str, local: str) -> str | None:
    """Copy the file to ``local``; returns what went wrong."""
    ssh = STATE.ssh
    if ssh is None:
        return "ssh not connected"
    os.makedirs(os.path.dirname(local), exist_ok=True)
    try:
        rc, _out, err = ssh.rsync_pull(
            remote_path, os.path.dirname(local), extra_args=["--inplace"], timeout=120)
    except (SSHError, OSError, subprocess.SubprocessError) as e:
        return f"rsync failed: {type(e).__name__}: {e}"
    if rc != 0:
        return f"rsync exit {rc}: {err.strip()}"
    if not os.path.isfile(local):
        return f"rsync reported success but local file missing: {local}"
    # The age of a copy and the order of removal count from the copying, so the file does not keep the time
    # it has on the cluster.
    with contextlib.suppress(OSError):
        os.utime(local, None)
    return None


def _make_room(local: str, protect_paths: set[str]) -> None:
    """Remove the oldest files if the new file ``local`` made the cache too large.

    The size index answers without a walk; only a removal walks, unless the index was just built.
    """
    pins = _pinned_paths()
    with _INDEX_LOCK:
        built_now = _cache_root() != _INDEX_ROOT
        index = _index_locked()
        _record_locked(local)
        _pinned, evictable = _split_bytes(index, pins)
    if evictable > Config.WebFetch.MAX_CACHE_BYTES:
        _evict_lru_until_under(Config.WebFetch.MAX_CACHE_BYTES, protect={local, *protect_paths},
                               rescan=not built_now)
