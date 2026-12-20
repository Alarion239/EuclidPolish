"""``CatalogObject`` — one Euclid catalogue object (a queried row).

Holds the object's sky position + PSF photometry and its per-``(band, size)``
cutout-download status, and (de)serialises a list of objects to the ``stars.csv``
catalog file with a stable provenance sidecar.

This is local-only: no network, no credentials. :class:`EuclidCatalog` produces
``CatalogObject`` instances from a live archive query; everything in this module
operates on objects already in hand.

The CSV schema is one row per object::

    id,ra,dec,magnitude,flux_psf_uJy,fluxerr_psf_uJy,kind,valid:<band>:<size>,...

Flag columns ``{kind}:{band}:{size}`` (``kind ∈ {valid, corrupted,
download_failed}``) grow lazily as ``(band, size)`` pairs are touched; a ``True``
cell sets that flag, an empty cell means "no info".
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from euclid_polish.catalog.validator import angular_separation_arcsec
from euclid_polish.config import Config
from euclid_polish.io import atomic
from euclid_polish.io.archive_values import number_of
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp

_LOGGER = logging.getLogger(__name__)

_FLAG_KINDS = ("valid", "corrupted", "download_failed")
_FLAG_RE = re.compile(r"^(valid|corrupted|download_failed):([^:]+):(\d+)$")
_BASE_COLS = ("id", "ra", "dec", "magnitude", "flux_psf_uJy", "fluxerr_psf_uJy", "kind")
_OPT_FLOAT_COLS = ("flux_psf_uJy", "fluxerr_psf_uJy")

#: Serialises catalog writes across threads — parallel band downloads share one
#: ``stars.csv`` and would otherwise race on the temp file.
_write_lock = threading.Lock()


class DamagedCatalogError(ValueError):
    """A ``stars.csv`` that exists but cannot be read."""


@dataclass
class CatalogObject:
    """A Euclid catalogue object: position, PSF photometry, download status."""

    ra: float
    dec: float
    id: int | None = None
    magnitude: float | None = None
    flux_psf_uJy: float | None = None
    fluxerr_psf_uJy: float | None = None
    kind: str = "star"
    flags: dict[str, dict[str, dict[str, bool]]] = field(
        default_factory=lambda: {k: {} for k in _FLAG_KINDS})

    def __post_init__(self) -> None:
        for k in _FLAG_KINDS:
            self.flags.setdefault(k, {})

    # ------------------------------------------------------------------
    # Per-(band, size) cutout-download status
    # ------------------------------------------------------------------

    def _read_flag(self, kind: str, band: str, size: int | None) -> bool:
        slot = self.flags.get(kind, {}).get(band, {})
        if not isinstance(slot, dict):
            return False
        if size is None:
            return any(slot.values())
        return bool(slot.get(str(size), False))

    def _write_flag(self, kind: str, band: str, size: int, value: bool) -> None:
        if value:
            self.flags.setdefault(kind, {}).setdefault(band, {})[str(size)] = True
        else:
            slot = self.flags.get(kind, {}).get(band, {})
            slot.pop(str(size), None)
            if not slot:
                self.flags.get(kind, {}).pop(band, None)

    def has_any(self, kind: str) -> bool:
        """True if *any* ``(band, size)`` flag of ``kind`` is set."""
        return any(any(sizes.values()) for sizes in self.flags.get(kind, {}).values()
                   if isinstance(sizes, dict))

    def is_valid(self, size: int | None = None, band: str = "VIS") -> bool:
        return self._read_flag("valid", band, size)

    def set_valid(self, size: int, band: str = "VIS") -> None:
        """Mark valid and clear any matching corrupted flag (a successful
        re-download supersedes a prior failure)."""
        self._write_flag("valid", band, size, True)
        self._write_flag("corrupted", band, size, False)

    def is_corrupted(self, size: int | None = None, band: str = "VIS") -> bool:
        return self._read_flag("corrupted", band, size)

    def set_corrupted(self, size: int, band: str = "VIS") -> None:
        self._write_flag("corrupted", band, size, True)
        self._write_flag("valid", band, size, False)

    def is_download_failed(self, size: int | None = None, band: str = "VIS") -> bool:
        return self._read_flag("download_failed", band, size)

    def set_download_failed(self, size: int, band: str = "VIS") -> None:
        self._write_flag("download_failed", band, size, True)

    def clear_download_failed(self, size: int, band: str = "VIS") -> None:
        """Drop a ``download_failed`` flag so the object is retried."""
        self._write_flag("download_failed", band, size, False)

    def valid_sizes(self, band: str = "VIS") -> list[int]:
        slot = self.flags.get("valid", {}).get(band, {})
        return [int(k) for k, ok in slot.items() if ok] if isinstance(slot, dict) else []

    def valid_bands(self, size: int | None = None) -> list[str]:
        """Bands with at least one valid cutout (``size=None`` accepts any)."""
        out: list[str] = []
        for band, sizes in self.flags.get("valid", {}).items():
            if not isinstance(sizes, dict):
                continue
            if size is None and any(sizes.values()) or size is not None and sizes.get(str(size), False):
                out.append(band)
        return out

    # ------------------------------------------------------------------
    # Row serialization
    # ------------------------------------------------------------------

    def to_row(self) -> dict[str, Any]:
        """This object as a flat CSV row dict (base scalars + flag columns)."""
        row: dict[str, Any] = {
            "id":        self.id,
            "ra":        number_of(self.ra),
            "dec":       number_of(self.dec),
            "magnitude": number_of(self.magnitude),
            "kind":      self.kind,
        }
        for k in _OPT_FLOAT_COLS:
            v = number_of(getattr(self, k))
            if v is not None:
                row[k] = v
        for kind in _FLAG_KINDS:
            for band, sizes in self.flags.get(kind, {}).items():
                for size, ok in sizes.items():
                    if ok:
                        row[f"{kind}:{band}:{size}"] = True
        return row

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> CatalogObject:
        """Build a :class:`CatalogObject` from a CSV row dict."""
        v = number_of(row.get("id"))
        obj_id = int(v) if v is not None else None
        ra = number_of(row.get("ra"))
        dec = number_of(row.get("dec"))
        raw_kind = row.get("kind")
        object_kind = raw_kind.strip() if isinstance(raw_kind, str) and raw_kind.strip() else "star"
        flags: dict[str, dict[str, dict[str, bool]]] = {k: {} for k in _FLAG_KINDS}
        for col, val in row.items():
            m = _FLAG_RE.match(str(col))
            if not m:
                continue
            truthy = val is True or (isinstance(val, str)
                                     and val.lower() in ("true", "1", "t"))
            if not truthy:
                continue
            flag_kind, band, size = m.group(1), m.group(2), m.group(3)
            flags[flag_kind].setdefault(band, {})[size] = True
        return cls(
            ra=ra if ra is not None else float("nan"),
            dec=dec if dec is not None else float("nan"),
            id=obj_id,
            magnitude=number_of(row.get("magnitude")),
            flux_psf_uJy=number_of(row.get("flux_psf_uJy")),
            fluxerr_psf_uJy=number_of(row.get("fluxerr_psf_uJy")),
            kind=object_kind,
            flags=flags,
        )

    # ------------------------------------------------------------------
    # Catalog file I/O (the whole stars.csv)
    # ------------------------------------------------------------------

    @classmethod
    def read(cls, path: str) -> list[CatalogObject]:
        """Read every object from a ``stars.csv`` catalog (empty list if absent).

        Raises
        ------
        DamagedCatalogError
            If the file is not a table with positions. It is not taken as empty, because the next write
            would then replace the catalog.
        """
        if not os.path.exists(path):
            return []
        try:
            df = pd.read_csv(path)
            absent = [name for name in ("ra", "dec") if name not in df.columns]
            if absent:
                raise ValueError(f"no column {' and '.join(absent)}")
        except ValueError as exc:
            raise DamagedCatalogError(
                f"{path} is damaged: {exc}. Put {path}.bak, the version before the last write, in its place, "
                "or rebuild the catalog from the cutouts with scripts/rebuild_stars_catalog.py") from exc
        return [
            cls.from_row({str(column): value for column, value in row.items()})
            for _, row in df.iterrows()
        ]

    @classmethod
    def write(cls, objects: list[CatalogObject], path: str) -> None:
        """Atomically write ``objects`` to ``path`` and stamp a stable prov id.

        The write renders to a unique temp file then renames, keeps a one-deep
        ``.bak`` of the prior catalog, and is serialised across threads. A stable
        :class:`ProvId` is minted once through the provenance store into
        ``<path>.prov.json`` and reused; a store failure leaves the catalog
        unstamped (the next write tries again) rather than failing the write.
        """
        out_dir = os.path.dirname(path) or "."
        os.makedirs(out_dir, exist_ok=True)
        rows = [o.to_row() for o in objects]
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(_BASE_COLS))
        flag_cols = sorted(c for c in df.columns if c not in _BASE_COLS)
        base = [c for c in _BASE_COLS if c in df.columns or not rows]
        df = df.reindex(columns=list(base) + flag_cols)
        with _write_lock:
            fd, tmp = tempfile.mkstemp(dir=out_dir,
                                       prefix=os.path.basename(path) + ".",
                                       suffix=".tmp")
            os.close(fd)
            try:
                df.to_csv(tmp, index=False)
                if os.path.exists(path):
                    with contextlib.suppress(OSError):
                        shutil.copy2(path, path + ".bak")
                os.replace(tmp, path)
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
        cls._ensure_prov(path)

    # -- provenance: a stable id per catalog file (minted once, reused) -- #

    @staticmethod
    def prov_id(path: str) -> ProvId | None:
        """The catalog's stable :class:`ProvId`, or ``None`` if it has no stamp that can be read."""
        stamp = path + ".prov.json"
        if not os.path.exists(stamp):
            return None
        try:
            with open(stamp, encoding="utf-8") as f:
                return Stamp.from_json(f.read()).id
        except (OSError, ValueError, KeyError, TypeError) as exc:
            _LOGGER.warning("The provenance id of %s cannot be read from %s: %r", path, stamp, exc)
            return None

    @staticmethod
    def _ensure_prov(path: str) -> None:
        """Give the catalog an id if it has none. A stamp that cannot be read stays as it is."""
        stamp = path + ".prov.json"
        if os.path.exists(stamp):
            return
        try:
            atomic.write_text(stamp, Stamp(id=default_store().mint(), schema_version=3).to_json())
        except (OSError, ValueError) as exc:
            _LOGGER.warning("The catalog %s is written without a provenance id: %r", path, exc)


def next_id(objects: list[CatalogObject]) -> int:
    """One past the largest assigned id (0 for an empty / id-less list)."""
    ids = [o.id for o in objects if isinstance(o.id, int)]
    return max(ids) + 1 if ids else 0


# ---------------------------------------------------------------------------
# List-level operations (dedup / ingest / aggregation)
# ---------------------------------------------------------------------------

def _is_duplicate(ra: float, dec: float, objects: list[CatalogObject],
                  tol_arcsec: float) -> bool:
    """True if ``(ra, dec)`` lies within ``tol_arcsec`` of any object's position."""
    return any(angular_separation_arcsec(ra, dec, o.ra, o.dec) < tol_arcsec for o in objects)


def merge_new(existing: list[CatalogObject],
              candidates: list[CatalogObject], *,
              tol_arcsec: float = Config.Matching.CATALOG_POSITION_TOL_ARCSEC,
              limit: int | None = None) -> dict[str, Any]:
    """Append non-duplicate ``candidates`` to ``existing`` with fresh ids.

    Candidates within ``tol_arcsec`` of an already-present object (existing or a
    just-added candidate) are skipped. ``limit`` caps how many are added. Mutates
    ``existing`` in place; returns ``{"added", "skipped", "objects"}``.
    """
    nid = next_id(existing)
    added = skipped = 0
    for cand in candidates:
        if limit is not None and added >= limit:
            break
        if _is_duplicate(cand.ra, cand.dec, existing, tol_arcsec):
            skipped += 1
            continue
        cand.id = nid
        existing.append(cand)
        nid += 1
        added += 1
    return {"added": added, "skipped": skipped, "objects": existing}


def by_status(objects: list[CatalogObject]) -> dict[str, list[CatalogObject]]:
    """Bucket objects by any-``(band, size)`` download status."""
    return {
        "valid":     [o for o in objects if o.has_any("valid")],
        "corrupted": [o for o in objects if o.has_any("corrupted")],
        "failed":    [o for o in objects if o.has_any("download_failed")],
        "pending":   [o for o in objects
                      if not o.has_any("valid")
                      and not o.has_any("corrupted")
                      and not o.has_any("download_failed")],
        "all":       objects,
    }


def summarize(objects: list[CatalogObject]) -> dict[str, Any]:
    """Aggregate counts over a catalog: totals, per-status, per-band, mag range."""
    buckets = by_status(objects)
    summary: dict[str, Any] = {
        "total":     len(objects),
        "valid":     len(buckets["valid"]),
        "corrupted": len(buckets["corrupted"]),
        "failed":    len(buckets["failed"]),
        "pending":   len(buckets["pending"]),
        "next_id":   next_id(objects),
    }
    summary["valid_by_band"] = {
        b.name: sum(1 for o in objects if o.is_valid(band=b.name))
        for b in Config.BANDS
    }
    mags = [o.magnitude for o in objects
            if o.magnitude is not None and np.isfinite(o.magnitude)]
    if mags:
        summary["mag_min"] = min(mags)
        summary["mag_max"] = max(mags)
    return summary
