"""The plan of the archive fields: five positions around each VIS pointing, and the manifest of them all.

The pointings are those of :mod:`euclid_polish_lab.catalog.sky_fields.vis_samples`. Their manifest is never
changed; this one records its checksum.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.coordinates import ICRS, SkyOffsetFrame, UnitSphericalRepresentation

from euclid_polish_lab.catalog.sky_fields import bundles, mosaics, parent_cutout, vis_samples
from euclid_polish_lab.eval.real_tiles.archive_manifest import (
    BAND_NAMES,
    COMPLETE_STATUSES,
    MANIFEST_KIND,
    MANIFEST_VERSION,
    POSITIONS_PER_PARENT,
    SAMPLE_COUNT,
    SOURCE_SAMPLE_COUNT,
    TILE_SIZE,
    compute_collection_fingerprint,
    compute_plan_fingerprint,
)
from euclid_polish_lab.sky.observation.q1_fields import Q1_FIELDS

__all__ = [
    "PARENT_DOWNLOAD_VIS_PIXELS", "WCS_TOLERANCE_PIXELS", "VisPointing", "VisSampling", "band_parents",
    "manifest_summary", "new_manifest", "read_vis_sampling", "resume_manifest",
]

_OFFSET_ARCSEC = 80.0
#: Name and offset to the east and north, in arcsec, of the positions around a pointing.
_PATTERN = (
    ("center", 0.0, 0.0),
    ("southwest", -_OFFSET_ARCSEC, -_OFFSET_ARCSEC),
    ("southeast", _OFFSET_ARCSEC, -_OFFSET_ARCSEC),
    ("northwest", -_OFFSET_ARCSEC, _OFFSET_ARCSEC),
    ("northeast", _OFFSET_ARCSEC, _OFFSET_ARCSEC),
)
#: The positions span 2 * (80 + 12.8) = 185.6 arcsec. The NISP cutouts are 192 arcsec wide, which leaves
#: 3.2 arcsec on each side for rounding and for the tilt of the mosaic.
PARENT_DOWNLOAD_VIS_PIXELS = 1920
_MINIMUM_PARENT_VIS_PIXELS = 1856
_SAFETY_MARGIN_ARCSEC = 3.2
#: The four bands must share their pixel grid within this distance.
WCS_TOLERANCE_PIXELS = 1.0e-3


@dataclass(frozen=True)
class VisPointing:
    """One downloaded VIS field, around which the archive fields are placed.

    Attributes
    ----------
    sample_id : int
        Its number, from 0.
    ra, dec : float
        Center in degrees.
    field : str
        Name of the Q1 deep field in the manifest.
    anchor_id : str
        The anchor that it was drawn around.
    slot : int
        Its number among the fields of the anchor.
    parent : mapping
        The VIS mosaic, whose ``parent_id`` no other pointing has.
    parent_id : str
        Identifier of that mosaic.
    output_path : str
        The file on the machine that downloaded it.
    """

    sample_id: int
    ra: float
    dec: float
    field: str
    anchor_id: str
    slot: int
    parent: Mapping[str, Any]
    parent_id: str
    output_path: str


@dataclass(frozen=True)
class VisSampling:
    """The checked manifest of the VIS pointings.

    Attributes
    ----------
    path : Path
        The manifest file.
    sha256 : str
        Its checksum.
    release : str
        Exact ``release_name`` of the archive.
    plan_fingerprint : str
        Checksum of the plan that chose the pointings.
    vis_pixels : int
        Side of a VIS field.
    pointings : tuple of VisPointing
        The pointings in the order of ``sample_id``.
    """

    path: Path
    sha256: str
    release: str
    plan_fingerprint: str
    vis_pixels: int
    pointings: tuple[VisPointing, ...]

    def bundle_path(self, pointing: VisPointing) -> Path:
        """The file of a pointing, which lies beside the manifest after both were copied elsewhere."""
        recorded = Path(pointing.output_path)
        if recorded.is_file():
            return recorded
        return Path(bundles.bundle_path(str(self.path.parent), pointing.sample_id))


def read_vis_sampling(path: Path) -> VisSampling:
    """Read the manifest of the VIS pointings; ValueError unless every one of them is complete."""
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except OSError as exc:
        raise ValueError(f"Cannot read source VIS sampling manifest {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Source VIS sampling manifest is invalid JSON: {path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Source VIS sampling manifest must be a JSON object")
    if manifest.get("kind") != vis_samples.MANIFEST_KIND:
        raise ValueError(f"Source manifest kind must be {vis_samples.MANIFEST_KIND!r}")
    if manifest.get("version") != vis_samples.MANIFEST_VERSION:
        raise ValueError(f"Source manifest version must be {vis_samples.MANIFEST_VERSION}")
    release = str(manifest.get("source_release") or "").strip()
    if not release:
        raise ValueError("Source VIS sampling manifest has no source_release")
    plan = manifest.get("plan")
    if not isinstance(plan, Mapping):
        raise ValueError("Source VIS sampling manifest has no acquisition plan")
    fingerprint = str(manifest.get("plan_fingerprint") or "")
    if fingerprint != vis_samples.plan_fingerprint(plan):
        raise ValueError("Source VIS sampling plan fingerprint is invalid")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != SOURCE_SAMPLE_COUNT:
        raise ValueError(
            f"Archive-field acquisition requires exactly {SOURCE_SAMPLE_COUNT} VIS parent samples")
    pointings: list[VisPointing] = []
    parent_ids: set[str] = set()
    for expected_id, sample in enumerate(samples):
        pointing = _read_pointing(sample, expected_id, release)
        if pointing.parent_id in parent_ids:
            raise ValueError(f"Source VIS parent {pointing.parent_id!r} is not independent")
        parent_ids.add(pointing.parent_id)
        pointings.append(pointing)
    return VisSampling(
        path=path, sha256=hashlib.sha256(raw).hexdigest(), release=release, plan_fingerprint=fingerprint,
        vis_pixels=int(plan["cutout_size_vis_pixels"]), pointings=tuple(pointings))


def _read_pointing(sample: Any, expected_id: int, release: str) -> VisPointing:
    """Check one sample of the manifest of the VIS pointings."""
    label = f"Source VIS sample {expected_id}"
    if not isinstance(sample, Mapping):
        raise ValueError(f"{label} is not an object")
    try:
        sample_id, ra, dec = int(sample["sample_id"]), float(sample["ra"]), float(sample["dec"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} has invalid identity") from exc
    if sample_id != expected_id or not (
            math.isfinite(ra) and math.isfinite(dec) and -90.0 <= dec <= 90.0):
        raise ValueError(f"{label} has invalid identity")
    if str(sample.get("status") or "").lower() not in COMPLETE_STATUSES:
        raise ValueError(f"{label} is not complete")
    parent_id, parent = str(sample.get("parent_id") or "").strip(), sample.get("parent")
    if not parent_id or not isinstance(parent, Mapping):
        raise ValueError(f"{label} has no exact parent")
    if str(parent.get("release_name") or "") != release:
        raise ValueError(f"{label} release is inconsistent")
    if str(parent.get("product_type") or "") != mosaics.MOSAIC_PRODUCT_TYPE:
        raise ValueError(f"{label} is not a MER mosaic")
    anchor_id, field = str(sample.get("anchor_id") or ""), str(sample.get("field") or "")
    if not anchor_id.strip():
        raise ValueError(f"{label} has no anchor_id")
    if field not in {known.name for known in Q1_FIELDS}:
        raise ValueError(f"{label} has no known Q1 field")
    return VisPointing(
        sample_id=sample_id, ra=ra, dec=dec, field=field, anchor_id=anchor_id,
        slot=int(sample.get("slot", 0)), parent=parent, parent_id=parent_id,
        output_path=str(sample.get("output_path") or ""))


def _plan(sampling: VisSampling) -> dict[str, Any]:
    """What is downloaded, as the manifest stores it; it names no folder, so the files can be moved."""
    return {
        "source_manifest_sha256": sampling.sha256,
        "source_plan_fingerprint": sampling.plan_fingerprint,
        "source_release": sampling.release,
        "source_sample_count": len(sampling.pointings),
        "positions_per_parent": POSITIONS_PER_PARENT,
        "cutout_size_vis_pixels": TILE_SIZE,
        "source_vis_size_vis_pixels": sampling.vis_pixels,
        "minimum_parent_download_size_vis_pixels": _MINIMUM_PARENT_VIS_PIXELS,
        "parent_download_size_vis_pixels": PARENT_DOWNLOAD_VIS_PIXELS,
        "parent_download_safety_margin_arcsec_per_edge": _SAFETY_MARGIN_ARCSEC,
        "bands": list(BAND_NAMES),
        "offset_pattern_arcsec": [
            {"position_index": index, "name": name, "east": east, "north": north}
            for index, (name, east, north) in enumerate(_PATTERN)
        ],
        "registration_method": (
            "exact celestial-WCS integer translation and common crop; no interpolation"
        ),
        "wcs_tolerance_pixels": WCS_TOLERANCE_PIXELS,
    }


def offset_position(ra: float, dec: float, east_arcsec: float, north_arcsec: float) -> tuple[float, float]:
    """The position, in degrees, that lies at an offset in the tangent plane of another one."""
    plane = SkyOffsetFrame(float(east_arcsec) * u.arcsec, float(north_arcsec) * u.arcsec,
                           origin=ICRS(float(ra) * u.deg, float(dec) * u.deg))
    position = plane.transform_to(ICRS()).represent_as(UnitSphericalRepresentation)
    assert isinstance(position, UnitSphericalRepresentation)
    return float(position.lon.deg % 360.0), float(position.lat.deg)


def _samples(sampling: VisSampling, plan_fingerprint: str) -> list[dict[str, Any]]:
    """Every position around every pointing, in the order of ``sample_id``."""
    samples: list[dict[str, Any]] = []
    for pointing in sampling.pointings:
        for position_index, (name, east, north) in enumerate(_PATTERN):
            sample_id = pointing.sample_id * POSITIONS_PER_PARENT + position_index
            ra, dec = offset_position(pointing.ra, pointing.dec, east, north)
            samples.append({
                "sample_id": sample_id,
                "field_id": sample_id,
                "source_sample_id": pointing.sample_id,
                "anchor_id": pointing.anchor_id,
                "source_slot": pointing.slot,
                "parent_id": pointing.parent_id,
                "field": pointing.field,
                "position_index": position_index,
                "position_name": name,
                "offset_east_arcsec": east,
                "offset_north_arcsec": north,
                "source_ra": pointing.ra,
                "source_dec": pointing.dec,
                "ra": ra,
                "dec": dec,
                "source_release": sampling.release,
                "source_plan_fingerprint": sampling.plan_fingerprint,
                "plan_fingerprint": plan_fingerprint,
                "archive_parents": {"VIS": dict(pointing.parent)},
                "status": "planned",
                "error": None,
                "output_path": None,
                "bands": {},
            })
    return samples


def new_manifest(sampling: VisSampling) -> dict[str, Any]:
    """The manifest of all the positions before any download."""
    plan = _plan(sampling)
    fingerprint = compute_plan_fingerprint(plan)
    manifest: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "kind": MANIFEST_KIND,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_release": sampling.release,
        "source": {
            "manifest_kind": vis_samples.MANIFEST_KIND,
            "manifest_version": vis_samples.MANIFEST_VERSION,
            "manifest_sha256": sampling.sha256,
            "plan_fingerprint": sampling.plan_fingerprint,
        },
        "plan": plan,
        "plan_fingerprint": fingerprint,
        "samples": _samples(sampling, fingerprint),
    }
    manifest["collection_fingerprint"] = compute_collection_fingerprint(manifest)
    return manifest


def resume_manifest(path: Path, sampling: VisSampling) -> dict[str, Any]:
    """Read the manifest of an earlier run; ValueError when it was made from another plan."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot reuse archive-field manifest: {exc}") from exc
    plan = _plan(sampling)
    expected = {"kind": MANIFEST_KIND, "version": MANIFEST_VERSION, "plan": plan,
                "plan_fingerprint": compute_plan_fingerprint(plan)}
    if (any(manifest.get(key) != value for key, value in expected.items())
            or len(manifest.get("samples") or []) != SAMPLE_COUNT):
        raise ValueError(
            "Existing archive-field manifest does not match the immutable "
            "source and 44-by-5 acquisition plan; pass --regenerate-catalog"
        )
    return manifest


def manifest_summary(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Number of planned, completed and failed samples and of completed mosaics, with the fingerprint."""
    samples = list(manifest.get("samples") or [])
    completed = [sample for sample in samples
                 if str(sample.get("status") or "").lower() in COMPLETE_STATUSES]
    return {
        "planned_samples": len(samples),
        "completed_samples": len(completed),
        "failed_samples": sum(sample.get("status") == "failed" for sample in samples),
        "independent_parent_count": len({str(sample.get("parent_id")) for sample in completed}),
        "collection_fingerprint": manifest.get("collection_fingerprint"),
    }


def band_parents(pointing: VisPointing, release: str) -> dict[str, dict[str, Any]]:
    """One mosaic per band that holds the cutout around a pointing; RuntimeError if a band has none."""
    radius_deg = parent_cutout.containing_radius_deg(PARENT_DOWNLOAD_VIS_PIXELS)
    parents: dict[str, dict[str, Any]] = {"VIS": dict(pointing.parent)}
    for band_name in BAND_NAMES[1:]:
        found, error = mosaics.covering_mosaics(
            pointing.ra, pointing.dec, radius_deg, band_name, release=release)
        if not found:
            raise RuntimeError(f"{band_name} exact parent: {error}")
        parents[band_name] = found[0]
    return parents
