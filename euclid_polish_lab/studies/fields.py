"""Fetch the fields attached to a study from holylabs into the local cache.

A field is a sky tile with every image that the compared models made of it. Its products are files
(``<name>.npz``, key ``data``, float32; the hole mask is uint8):

* ``member_<N>`` — the SR of one model, in the study's model order;
* ``mean``, ``gate`` — the combined images of a study of an ensemble;
* ``lr`` — the LR input (a blackout field's is the stamped LR);
* ``hr`` — the raw target record (synthetic fields; the metrics' blurred
  target is ``blur_target_array(hr, target.fwhm_arcsec)``);
* ``mask`` — a blackout field's hole mask;

plus ``truth.json`` (the record's source catalog; empty for real tiles)
and ``field.json`` (identity, member labels, grids, pixel scales, WCS, and
the sha256 of every product).
"""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from euclid_polish.io.checksums import file_sha256
from euclid_polish_lab.io import disk
from euclid_polish_lab.studies.cache import CORE_PRODUCTS, FieldCache, claim, product_file


class FetchError(RuntimeError):
    """A product did not arrive intact (sha256 mismatch or transfer error)."""


#: One fetch at a time: the budget, the disk margin and the LRU accounting
#: hold for the whole admit → evict → pull → verify → record sequence.
_FETCH_LOCK = threading.Lock()


def core_products(record: Mapping[str, Any]) -> list[str]:
    """The products "Fetch field" brings (those this field has)."""
    products = record.get("products") or {}
    return [name for name in CORE_PRODUCTS if name in products]


def member_products(record: Mapping[str, Any]) -> list[str]:
    return [name for name in (record.get("products") or {}) if name.startswith("member_")]


def fetch_request(record: Mapping[str, Any], products: str | Sequence[str] | None
                  ) -> tuple[list[str], bool]:
    """``(product names, fit)`` of a fetch request: ``None``/``"core"`` → the
    core products; ``"members"`` → every member SR that fits (``fit``);
    else explicit product names (:class:`ValueError` for unknown ones)."""
    if products is None or products == "core":
        return core_products(record), False
    if products == "members":
        return member_products(record), True
    names = [str(p).strip() for p in ([products] if isinstance(products, str) else products)
             if str(p).strip()]
    unknown = [name for name in names if name not in (record.get("products") or {})]
    if unknown or not names:
        raise ValueError(f"{record.get('fid')} has no product(s) {', '.join(unknown) or '(none)'}")
    return names, False


def _pull_verified(ssh: Any, fid: str, name: str, info: Mapping[str, Any], remote_dir: str,
                   partial: Path, target: Path) -> None:
    """Pull one product file, check its sha256, move it into the cache and
    stamp it used NOW (rsync keeps the holylabs mtime, the LRU needs local use)."""
    shutil.rmtree(partial, ignore_errors=True)
    filename = product_file(name)
    rc, _out, err = ssh.rsync_pull(f"{remote_dir.rstrip('/')}/{filename}", str(partial),
                                   timeout=3600)
    pulled = partial / filename
    if rc != 0 or not pulled.is_file():
        raise FetchError(f"{fid}: fetching {name} failed "
                          f"(rsync exit {rc}: {str(err).strip()[:300]})")
    if file_sha256(pulled) != info.get("sha256"):
        raise FetchError(f"{fid}: {name} does not match the study's sha256")
    os.replace(pulled, target)
    os.utime(target)


def fetch_field(ssh: Any, study_id: str, record: dict[str, Any], remote_dir: str,
                cache: FieldCache, *, products: str | Sequence[str] | None = None,
                check: Callable[[], None] | None = None,
                progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """Copy products of an attached field from holylabs into ``cache``, one
    file at a time, each verified against the manifest's sha256 (see
    :func:`fetch_request`). Cached products are only marked recently used.
    Least recently used products of OTHER fields are evicted to fit the
    budget; a product that cannot fit (budget or the 5 GiB disk margin)
    raises :class:`disk.DiskSpaceError` — or, for ``"members"``,
    ends the fetch with the rest listed as ``skipped``."""
    fid = str(record["fid"])
    manifest_products = record.get("products") or {}
    names, fit = fetch_request(record, products)
    fetched: list[str] = []
    skipped: list[str] = []
    with _FETCH_LOCK:
        directory = cache.field_dir(study_id, fid)
        directory.mkdir(parents=True, exist_ok=True)
        partial = directory.parent / f".{fid}.partial"
        try:
            for position, name in enumerate(names):
                if check is not None:
                    check()
                if progress is not None:
                    progress(position, len(names), f"{fid} · {name}")
                if name in cache.cached_products(study_id, fid, manifest_products):
                    cache.touch(study_id, fid, name)
                    continue
                info = manifest_products[name]
                need = int(info.get("bytes") or 0)
                own = [cache.product_path(study_id, fid, n)
                       for n in cache.cached_products(study_id, fid)]
                if not (need <= cache.budget and cache.make_room(need, keep=own)):
                    if fit:
                        skipped = names[position:]
                        break
                    raise disk.DiskSpaceError(
                        f"cannot fetch {fid} · {name} ({need / 1024 ** 2:.0f} MB): the field "
                        f"cache holds at most {cache.budget / 1024 ** 3:.1f} GiB and this "
                        "field's own products stay", needed=need,
                        free=disk.free_bytes(cache.root))
                try:
                    # Only the margin check raises DiskSpaceError here.
                    with claim(cache.root, need, min_free=cache.min_free):
                        _pull_verified(ssh, fid, name, info, remote_dir, partial,
                                       cache.product_path(study_id, fid, name))
                except disk.DiskSpaceError:
                    if fit:
                        skipped = names[position:]
                        break
                    raise
                cache.record(study_id, fid, name, info)
                fetched.append(name)
        finally:
            shutil.rmtree(partial, ignore_errors=True)
    if progress is not None:
        progress(len(names), len(names), f"{fid} fetched")
    return {"fid": fid, "fetched": fetched, "skipped": skipped,
            "cached": sorted(cache.cached_products(study_id, fid, manifest_products)),
            "bytes": sum(int(manifest_products[n].get("bytes") or 0) for n in fetched)}


__all__ = ["FetchError", "core_products", "fetch_field", "fetch_request", "member_products"]
