"""The star catalog and the star cutouts of FASRC, as they are copied on this machine."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
from operator import itemgetter
from typing import Any

from euclid_polish.catalog.catalog_object import CatalogObject, DamagedCatalogError, summarize
from euclid_polish.config import Config
from euclid_polish.io.fasrc_cache import local_path_for
from euclid_polish.io.fs_stamp import stat_key
from euclid_polish.web import fasrc_config, fasrc_fetcher
from euclid_polish.web.errors import refusing
from euclid_polish.web.remote import STATE, SSHError


def catalog_remote_path() -> str:
    """Remote path of the catalog the FASRC-side query writes."""
    return fasrc_fetcher.stars_catalog_remote_path()


def pulled_catalog_dir(force: bool = True) -> str | None:
    """Pull the FASRC ``stars.csv`` into the local cache; return the dir
    holding it (the ``<dir>/stars.csv`` the catalog reads), or None if the
    remote catalog isn't there / can't be fetched.

    The brightest-N query runs on the FASRC login node and writes the
    catalog to netscratch ``$DATA_DIR/euclid_stars``. The laptop UI must
    read *that* copy — never a stale local one — for the summary + plots,
    so we rsync it down on demand.

    A non-forced read (navigation) falls back to the last synchronised copy
    when the pull fails — FASRC offline, or the cache older than the fetch
    TTL with the pull refused: a stale mirror beats "no catalogue". A forced
    read (an explicit refresh) reports the failure instead."""
    res = fasrc_fetcher.fetch_one_file(catalog_remote_path(), force=force)
    if not res.ok or not res.local_path or not os.path.isfile(res.local_path):
        return None if force else cached_catalog_dir()
    return os.path.dirname(res.local_path)


def cached_catalog_dir() -> str | None:
    """Directory of the already-synchronised stellar catalog, if present.

    Presentation renders are cache-only: opening a figure page must not turn
    into an implicit rsync or require a live FASRC connection.
    """
    local = local_path_for(catalog_remote_path())
    return os.path.dirname(local) if os.path.isfile(local) else None


def catalog_cache_info() -> dict[str, Any]:
    """Freshness of the synchronised FASRC ``stars.csv`` mirror (no SSH):
    ``{present, path (remote), local_path, size_bytes, mtime, age_s}`` — the
    mtime is the time of the last pull (the fetcher stamps it)."""
    remote = catalog_remote_path()
    local = local_path_for(remote)
    try:
        st = os.stat(local)
    except OSError:
        return {"present": False, "path": remote, "local_path": None, "size_bytes": None,
                "mtime": None, "age_s": None}
    return {"present": True, "path": remote, "local_path": local, "size_bytes": int(st.st_size),
            "mtime": float(st.st_mtime), "age_s": max(0.0, time.time() - float(st.st_mtime))}


#: A cutout size and the stars that have a cutout of this size in every band.
FourBandStars = tuple[int | None, list[CatalogObject]]

_CATALOG_LOCK = threading.Lock()
_CATALOG_MEMO: dict[str, tuple[tuple, list[CatalogObject]]] = {}
_VALID4_MEMO: dict[str, tuple[tuple, FourBandStars]] = {}


def read_catalog_objects(path: str) -> list[CatalogObject]:
    """``CatalogObject.read(path)`` memoised per file state (the 43k-row
    mirror takes ~1.3 s to parse; the cutouts viewer asks per cube)."""
    if not os.path.isfile(path):
        return []
    real = os.path.realpath(path)
    key = stat_key(real)
    with _CATALOG_LOCK:
        hit = _CATALOG_MEMO.get(real)
        if hit is not None and hit[0] == key:
            return hit[1]
    with refusing(DamagedCatalogError, status=500):
        objects = CatalogObject.read(real)
    with _CATALOG_LOCK:
        _CATALOG_MEMO.clear()                   # one catalogue at a time
        _CATALOG_MEMO[real] = (key, objects)
    return objects


def four_band_star_objects() -> FourBandStars:
    """Stars valid in all four bands at one common cutout size, from the
    synchronised ``stars.csv`` (no SSH, no rsync).

    Returns the size with the most such stars and their catalog rows by id, or
    ``(None, [])`` without a catalog or such a star."""
    cat_dir = cached_catalog_dir()
    if cat_dir is None:
        return None, []
    path = os.path.join(cat_dir, Config.CATALOG_FILE)
    real = os.path.realpath(path)
    key = stat_key(real)
    with _CATALOG_LOCK:
        hit = _VALID4_MEMO.get(real)
        if hit is not None and hit[0] == key:
            return hit[1]
    result = select_four_band_stars(read_catalog_objects(path))
    with _CATALOG_LOCK:
        _VALID4_MEMO.clear()
        _VALID4_MEMO[real] = (key, result)
    return result


def four_band_stars() -> tuple[int | None, list[int]]:
    """:func:`four_band_star_objects` with the ids only."""
    size, objects = four_band_star_objects()
    return size, [int(o.id) for o in objects if o.id is not None]


def select_four_band_stars(objects: list[CatalogObject]) -> FourBandStars:
    if not objects:
        return None, []
    band_names = [b.name for b in Config.BANDS]
    by_size: dict[int, list[tuple[int, CatalogObject]]] = {}
    for o in objects:
        # Sizes valid in EVERY band = intersection of each band's valid sizes;
        # any band with no valid size disqualifies the star.
        per_band: list[set[int]] | None = []
        for bn in band_names:
            sizes = set(o.valid_sizes(bn))
            if not sizes:
                per_band = None
                break
            per_band.append(sizes)
        if per_band is None or o.id is None:
            continue
        for sz in set.intersection(*per_band):
            by_size.setdefault(sz, []).append((int(o.id), o))
    if not by_size:
        return None, []
    best = max(by_size, key=lambda sz: len(by_size[sz]))
    return best, [star for _, star in sorted(by_size[best], key=itemgetter(0))]


def local_star_cutout(band: str, sid: int, size: int) -> str:
    """Path of star ``sid``'s ``band`` cutout under ``data/euclid_stars/cutouts/<band>/``.

    It is copied from FASRC the first time and kept: later views read the saved file. Raises
    :class:`SSHError` with the reason when it is not here and cannot be copied."""
    local_dir = Config.cutout_dir_for_band(
        band, root=os.path.join(Config.DEFAULT_OUTPUT_DIR, Config.CUTOUTS_SUBDIR))
    fname = f"star_{int(sid):04d}_{int(size)}.fits"
    local_path = os.path.join(local_dir, fname)
    if os.path.isfile(local_path):
        return local_path
    if STATE.ssh is None or not STATE.ssh.is_connected():
        raise SSHError("it is not on this machine, and FASRC is not connected")
    remote = f"{fasrc_config.load().data_dir}/euclid_stars/cutouts/{band}/{fname}"
    try:
        code, _out, err = STATE.ssh.rsync_pull(remote, local_dir, timeout=120)
        failure = f"rsync ended with code {code}: {err.strip()}" if code else None
    except (OSError, subprocess.TimeoutExpired) as exc:
        failure = str(exc)
    if failure is None:
        return local_path
    # rsync keeps the part that arrived, under the name of the whole file.
    with contextlib.suppress(FileNotFoundError):
        os.remove(local_path)
    raise SSHError(f"the copy from FASRC failed ({failure})")


def _catalog_status_at(cat_dir: str | None) -> dict[str, Any]:
    """Summary of the ``stars.csv`` in ``cat_dir`` (``present: False`` if none)."""
    if cat_dir is None:
        return {"present": False}
    path = os.path.join(cat_dir, Config.CATALOG_FILE)
    if not os.path.exists(path):
        return {"present": False}
    summary = summarize(read_catalog_objects(path))
    # Show the *remote* path so the page makes clear this is the FASRC
    # (netscratch) catalog, not the local cache copy we render from.
    return {"present": True, "summary": summary,
            "path": catalog_remote_path()}


def pulled_catalog_status() -> dict[str, Any]:
    """Re-pull the FASRC catalogue (forced rsync), then summarise it."""
    return _catalog_status_at(pulled_catalog_dir())


def cached_catalog_status() -> dict[str, Any]:
    """Summary of the already-synchronised catalogue — no SSH, no rsync
    (``GET /api/status``); ``POST /api/status/refresh-catalog`` re-pulls."""
    return {**_catalog_status_at(cached_catalog_dir()), "cached": True}
