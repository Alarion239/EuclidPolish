"""The four-band Euclid fields around the pointings of the VIS noise samples.

FASRC makes the collection; here it is one manifest (:mod:`.archive_manifest`) and one FITS file per
sample. :func:`load_collection` is the only way in: nobody lists the folder or trusts a path of the
remote host.
"""

from __future__ import annotations

import copy
import json
import math
import os
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyError

from euclid_polish.config import Config
from euclid_polish.io import fits_values
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from euclid_polish_lab.eval.real_tiles import archive_manifest
from euclid_polish_lab.eval.real_tiles.archive_manifest import (
    BAND_NAMES,
    TILE_SIZE,
    ArchiveField,
    ArchiveFieldError,
    Manifest,
    Plan,
)
from euclid_polish_lab.io import fs_stamp
from euclid_polish_lab.sky.observation.q1_fields import q1_field_for

ARCHIVE_FIELDS_SUBDIR = Config.EuclidSky.ARCHIVE_FIELDS_SUBDIR
ARCHIVE_FIELDS_MANIFEST = Config.EuclidSky.ARCHIVE_FIELDS_MANIFEST_FILENAME
SOURCE_SAMPLING_SUBDIR = "vis_noise_samples"
SOURCE_SAMPLING_MANIFEST = "vis_noise_sampling_manifest.json"
#: Positions left out of real-vs-synthetic comparisons. Each source VIS pointing
#: was placed at least 30" from a saved Q1 star, so its center tile
#: under-samples bright stars; the four ±80" offset tiles are not steered.
COMPARISON_EXCLUDED_POSITIONS: frozenset[str] = frozenset({"center"})
_TOTAL_ELECTRON_UNITS = frozenset({
    "e-", "e-/pixel", "electron", "electron/pixel", "electrons",
    "electrons/pixel",
})
ARCHIVE_RATE_UNITS = frozenset({
    "", "adu/s", "adu/sec", "count/s", "count/sec", "counts/s",
    "counts/sec", "electron/s", "electron/sec", "electrons/s",
    "electrons/sec", "e-/s", "e-/sec",
})


def collection_root() -> Path:
    """Return the relocatable local collection root."""
    return Path(Config.EUCLID_SKY_DIR) / ARCHIVE_FIELDS_SUBDIR


def manifest_path() -> Path:
    return collection_root() / ARCHIVE_FIELDS_MANIFEST


def source_manifest_path() -> Path:
    return Path(Config.EUCLID_SKY_DIR) / SOURCE_SAMPLING_SUBDIR / SOURCE_SAMPLING_MANIFEST


def position_field(field: ArchiveField) -> str:
    """The Q1 deep field that holds the position, else the stored name.

    The stored name cannot be shown or grouped by: early manifests swapped EDF-F and EDF-S.
    """
    return q1_field_for(field.ra, field.dec) or field.field


@dataclass(frozen=True)
class Collection:
    """The fields of one checked manifest.

    Attributes
    ----------
    path : Path
        The manifest; the files lie in ``cutouts/`` beside it.
    manifest : Manifest
        Its checked content.
    """

    path: Path
    manifest: Manifest

    @property
    def fields(self) -> tuple[ArchiveField, ...]:
        """The downloaded fields in the order of ``sample_id``."""
        return self.manifest.fields

    @property
    def comparison_fields(self) -> tuple[ArchiveField, ...]:
        """The fields that sample the sky fairly, without :data:`COMPARISON_EXCLUDED_POSITIONS`."""
        return tuple(field for field in self.fields
                     if field.position_name not in COMPARISON_EXCLUDED_POSITIONS)

    def field(self, sample_id: int) -> ArchiveField:
        """The field of one ``sample_id``; :class:`ArchiveFieldError` when it is not downloaded."""
        for field in self.fields:
            if field.sample_id == sample_id:
                return field
        raise ArchiveFieldError(f"archive sample {sample_id} is unavailable")

    def load(self, field: ArchiveField) -> np.ndarray:
        """The pixels of a field as ``(256, 256, 4)`` electrons; the file must match the manifest."""
        if not field.path.is_file():
            raise ArchiveFieldError(f"archive field bundle is unavailable: {field.path}")
        if archive_manifest.file_sha256(field.path) != field.bundle_sha256:
            raise ArchiveFieldError(f"{field.path}: bundle SHA256 does not match the manifest")
        try:
            with fits.open(field.path, memmap=False) as hdul:
                hdul.verify("exception")
                return _read_bundle(hdul, field, self.manifest.plan)
        except ArchiveFieldError:
            raise
        except (OSError, ValueError, VerifyError) as exc:
            raise ArchiveFieldError(f"archive field bundle is unreadable: {field.path}") from exc

    def currentness(self, source_file: Path | None = None) -> dict[str, Any]:
        """Whether the pointings on this machine are still the ones the collection was made from."""
        plan = self.manifest.plan
        source = _SourcePointings.read(source_file or source_manifest_path())
        reasons = source.reasons_against(plan)
        return {
            "current": not reasons,
            "reasons": reasons,
            "source_manifest_path": str(source.path),
            "source_manifest_sha256": source.sha256,
            "local_source_manifest_sha256": source.local_sha256,
            "expected_source_manifest_sha256": plan.source_manifest_sha256,
            "source_plan_fingerprint": plan.source_fingerprint,
        }


def load_collection(path: Path | None = None) -> Collection:
    """Read the collection of this machine, or of another manifest; :class:`ArchiveFieldError` if invalid."""
    target = path or manifest_path()
    return Collection(target, archive_manifest.read_manifest(target))


def normalized_unit(header: fits.Header) -> str:
    """The ``BUNIT`` of a header in lower case without spaces, empty when it has none."""
    return "".join(str(header.get("BUNIT") or "").strip().lower().split())


def _band_electrons(data: np.ndarray, header: fits.Header, band_name: str, path: Path) -> np.ndarray:
    unit = normalized_unit(header)
    if unit in _TOTAL_ELECTRON_UNITS:
        converted = np.asarray(data, dtype=np.float64)
    else:
        if unit not in ARCHIVE_RATE_UNITS:
            raise ArchiveFieldError(f"{path}: unsupported {band_name} BUNIT {unit!r}")
        try:
            zeropoint = fits_values.number(header, "MAGZERO")
        except (KeyError, ValueError) as exc:
            raise ArchiveFieldError(
                f"{path}: {band_name} archive-rate image needs finite MAGZERO"
            ) from exc
        if not math.isfinite(zeropoint):
            raise ArchiveFieldError(
                f"{path}: {band_name} archive-rate image needs finite MAGZERO"
            )
        converted = np.asarray(data, dtype=np.float64) * adu_per_s_to_electrons_factor(
            zeropoint, Config.get_band(band_name),
        )
    if not np.all(np.isfinite(converted)):
        raise ArchiveFieldError(f"{path}: {band_name} contains non-finite pixels")
    return np.asarray(converted, dtype=np.float32)


def _validate_primary(
    header: fits.Header,
    field: ArchiveField,
    plan: Plan,
) -> None:
    expected = {
        "SAMPLEID": field.sample_id,
        "SRC_ID": field.source_sample_id,
        "PARENT": field.parent_id,
        "Q1FIELD": field.field,
        "RELEASE": field.source_release,
        "SRCPLAN": field.source_plan_fingerprint,
        "PLANHASH": plan.fingerprint,
    }
    for key, wanted in expected.items():
        if str(header.get(key)) != str(wanted):
            raise ArchiveFieldError(
                f"{field.path}: FITS {key}={header.get(key)!r} disagrees with {wanted!r}"
            )
    for key, wanted in (("RA", field.ra), ("DEC", field.dec)):
        try:
            actual = fits_values.number(header, key)
        except (KeyError, ValueError) as exc:
            raise ArchiveFieldError(f"{field.path}: FITS {key} is invalid") from exc
        if not math.isfinite(actual) or not np.isclose(actual, wanted, rtol=0.0, atol=1e-8):
            raise ArchiveFieldError(
                f"{field.path}: FITS {key}={actual!r} disagrees with {wanted!r}"
            )


def _read_bundle(hdul: fits.HDUList, field: ArchiveField, plan: Plan) -> np.ndarray:
    """The four bands of an opened file, after checking its layout."""
    if len(hdul) != len(BAND_NAMES) + 1:
        raise ArchiveFieldError(f"{field.path}: expected one primary and four image HDUs")
    primary, *images = hdul
    if not isinstance(primary, fits.PrimaryHDU) or primary.data is not None:
        raise ArchiveFieldError(f"{field.path}: primary HDU must be dataless")
    _validate_primary(primary.header, field, plan)
    bands: list[np.ndarray] = []
    for band_name, hdu in zip(BAND_NAMES, images, strict=True):
        if not isinstance(hdu, (fits.ImageHDU, fits.CompImageHDU)) or hdu.data is None:
            raise ArchiveFieldError(f"{field.path}: {band_name} is not an image HDU")
        if hdu.name != band_name:
            raise ArchiveFieldError(f"{field.path}: image HDUs must be ordered as {list(BAND_NAMES)!r}")
        data = np.asarray(hdu.data)
        if data.shape != (TILE_SIZE, TILE_SIZE):
            raise ArchiveFieldError(f"{field.path}: {band_name} shape is {data.shape}, expected "
                                    f"{TILE_SIZE}x{TILE_SIZE}")
        bands.append(_band_electrons(data, hdu.header, band_name, field.path))
    return np.stack(bands, axis=-1).astype(np.float32, copy=False)


@dataclass(frozen=True)
class _SourcePointings:
    """The manifest of the VIS pointings on this machine, ``payload`` ``None`` when it cannot be read.

    Copying that manifest rewrites it and adds a ``sync`` block, so its own checksum
    (``local_sha256``) differs from the one on FASRC. ``sha256`` is the recorded checksum of the
    remote file, and the local one for a manifest without that block.
    """

    path: Path
    payload: Any
    sha256: str | None
    local_sha256: str | None

    @classmethod
    def read(cls, path: Path) -> _SourcePointings:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            local = archive_manifest.file_sha256(path)
        except (OSError, ValueError):
            return cls(path, None, None, None)
        sync = payload.get("sync") if isinstance(payload, Mapping) else None
        remote = str(sync.get("remote_manifest_sha256") or "").lower() if isinstance(sync, Mapping) else ""
        return cls(path, payload, remote if archive_manifest.is_sha256(remote) else local, local)

    def reasons_against(self, plan: Plan) -> list[str]:
        """Why a collection made from ``plan`` is not current; empty when it is."""
        if self.sha256 is None:
            return ["source VIS-pointing manifest is unavailable"]
        reasons = []
        if not isinstance(self.payload, Mapping):
            reasons.append("source VIS-pointing manifest is not a JSON object")
        if self.sha256 != plan.source_manifest_sha256:
            reasons.append("source VIS-pointing manifest has changed")
        if isinstance(self.payload, Mapping):
            if self.payload.get("kind") != "euclid_vis_noise_sampling":
                reasons.append("source VIS-pointing manifest kind is invalid")
            if self.payload.get("version") != 1:
                reasons.append("source VIS-pointing manifest version is invalid")
            if str(self.payload.get("source_release") or "") != plan.source_release:
                reasons.append("source archive release has changed")
            if str(self.payload.get("plan_fingerprint") or "") != plan.source_fingerprint:
                reasons.append("source VIS-pointing plan has changed")
        return reasons


#: ``availability`` answers by the stamp of every file they read (the
#: collection root two levels deep — manifest + files — and the source
#: manifest): every page about realism asks, and one answer reads the whole manifest.
_AVAILABILITY: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
_AVAILABILITY_MAX = 8
_AVAILABILITY_LOCK = threading.Lock()


def availability() -> dict[str, Any]:
    """Whether the collection can be used, why not, and how many fields and pointings it has.

    It never raises for an invalid collection. The answer is kept until one of its files changes;
    each caller gets its own copy.
    """
    target, source_target = manifest_path(), source_manifest_path()
    key = (os.fspath(target), fs_stamp.tree_stamp(target.parent, 2), fs_stamp.stat_key(source_target))
    with _AVAILABILITY_LOCK:
        cached = _AVAILABILITY.get(key)
    if cached is None:
        cached = _availability(target)
        with _AVAILABILITY_LOCK:
            _AVAILABILITY[key] = cached
            while len(_AVAILABILITY) > _AVAILABILITY_MAX:
                _AVAILABILITY.popitem(last=False)
    return copy.deepcopy(cached)


def _count(names: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(names).items()))


def _availability(target: Path) -> dict[str, Any]:
    base: dict[str, Any] = {
        "available": target.is_file(),
        "valid": False,
        "ready": False,
        "complete": False,
        "current": False,
        "reasons": [],
        "sample_count": 0,
        "planned_sample_count": 0,
        "parent_count": 0,
        "fields": {},
        "stored_fields": {},
        "comparison_sample_count": 0,
        "comparison_fields": {},
        "comparison_excluded_positions": sorted(COMPARISON_EXCLUDED_POSITIONS),
        "bands": list(BAND_NAMES),
        "tile_size": TILE_SIZE,
        "manifest_path": str(target),
        "manifest_fingerprint": None,
        "collection_fingerprint": None,
        "source_release": None,
        "source_plan_fingerprint": None,
        "source_manifest_sha256": None,
    }
    if not target.is_file():
        base["reasons"] = ["multipoint archive manifest is unavailable"]
        return base
    try:
        collection = load_collection(target)
        provenance = collection.currentness()
        manifest_sha = archive_manifest.file_sha256(target)
    except ArchiveFieldError as exc:
        base["reasons"] = [str(exc)]
        return base
    manifest, fields, compared = collection.manifest, collection.fields, collection.comparison_fields
    missing = sum(not field.path.is_file() for field in fields)
    planned = manifest.planned_samples
    complete = len(fields) == planned and not missing
    reasons = list(provenance["reasons"])
    if missing:
        reasons.append(f"{missing} synchronized FITS bundles are missing")
    if len(fields) != planned:
        reasons.append(f"only {len(fields)} of {planned} planned samples are complete")
    return base | {
        "valid": True,
        # Stronger than "the files exist": the viewer and the population comparison never use
        # a collection that is partial or made from older pointings.
        "ready": complete and provenance["current"],
        "complete": complete,
        "current": provenance["current"],
        "reasons": reasons,
        "sample_count": len(fields),
        "planned_sample_count": planned,
        "parent_count": len({field.parent_id for field in fields}),
        "fields": _count(position_field(field) for field in fields),
        "stored_fields": _count(field.field for field in fields),
        "comparison_sample_count": len(compared),
        "comparison_fields": _count(position_field(field) for field in compared),
        "manifest_fingerprint": manifest_sha,
        "collection_fingerprint": manifest.collection_fingerprint,
        "source_release": manifest.plan.source_release,
        "source_plan_fingerprint": manifest.plan.source_fingerprint,
        "source_manifest_sha256": manifest.plan.source_manifest_sha256,
    }
