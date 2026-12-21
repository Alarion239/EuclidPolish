"""Large VIS fields, one per mosaic, spread evenly over the Q1 deep fields, for measuring the noise.

A manifest freezes the choice of the positions and records every download, so that a stopped run goes on
where it ended. ``scripts/fasrc_download_euclid_sky_cutouts.py --sampling-mode star-support`` makes it.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.io.fits.verify import VerifyError

from euclid_polish.config import Config
from euclid_polish.io.checksums import file_sha256
from euclid_polish.io.fits_values import image_hdu, images, number
from euclid_polish.observability.reporter import Reporter
from euclid_polish.settings import ContextThreadPool
from euclid_polish_lab.catalog.sky_fields import mosaics, parent_cutout, pointings, star_support
from euclid_polish_lab.catalog.sky_fields.bundles import SkyPosition, bundle_path, write_bundle
from euclid_polish_lab.io.atomic import write_text
from euclid_polish_lab.sky.observation.q1_fields import Q1_FIELDS

__all__ = [
    "MANIFEST_KIND", "MANIFEST_NAME", "MANIFEST_VERSION", "SUBDIR", "SamplingPlan", "download_samples",
    "manifest_summary", "new_manifest", "plan_fingerprint", "read_manifest", "save_manifest",
]

MANIFEST_KIND = "euclid_vis_noise_sampling"
MANIFEST_VERSION = 1
MANIFEST_NAME = "vis_noise_sampling_manifest.json"
#: Folder of the samples under ``Config.EUCLID_SKY_DIR``.
SUBDIR = "vis_noise_samples"
#: A cutout may be larger than asked for by this fraction.
MAX_OVERSIZE_FRACTION = 0.01
_REBUILD = "pass --regenerate-catalog to build a new sampling plan"


@dataclass(frozen=True)
class SamplingPlan:
    """Everything that decides which fields are downloaded.

    Attributes
    ----------
    star_support_csv : str
        Catalog of stars, which shows what part of the sky was observed.
    source_release : str
        Exact ``release_name`` of the archive.
    seed : int
        Seed of the clustering and of the positions.
    n_clusters, samples_per_cluster : int
        Number of anchors, and of fields around each.
    support_cell_area_deg2 : float
        Solid angle of the cells that the stars are collapsed into.
    jitter_radius_deg : float
        Radius around an anchor in which its fields are drawn.
    avoid_star_arcsec : float
        Smallest distance of a field center from a star.
    minimum_sample_separation_arcmin : float
        Smallest distance between field centers.
    candidates_per_sample : int
        Positions drawn for each field, since some are not covered by one mosaic.
    cutout_size_vis_pixels : int
        Side of a field.
    """

    star_support_csv: str
    source_release: str
    seed: int
    n_clusters: int
    samples_per_cluster: int
    support_cell_area_deg2: float
    jitter_radius_deg: float
    avoid_star_arcsec: float
    minimum_sample_separation_arcmin: float
    candidates_per_sample: int
    cutout_size_vis_pixels: int

    def payload(self) -> dict[str, Any]:
        """The plan as the manifest stores it, with the checksum of the star catalog."""
        path = str(Path(self.star_support_csv).resolve())
        return {**asdict(self), "star_support_csv": path, "stars_csv_sha256": file_sha256(path)}

    def anchors(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The anchors and the stars that they were found from."""
        return star_support.build_anchors(
            self.star_support_csv, n_clusters=self.n_clusters,
            cell_area_deg2=self.support_cell_area_deg2, seed=self.seed)


def plan_fingerprint(plan: Mapping[str, Any]) -> str:
    """Checksum of a stored plan."""
    encoded = json.dumps(
        plan, allow_nan=False, separators=(",", ":"), sort_keys=True,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def save_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Replace the manifest file in one step."""
    write_text(path, json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))


def read_manifest(path: Path, plan: SamplingPlan) -> dict[str, Any]:
    """Read a manifest that a run with ``plan`` can continue.

    Raises
    ------
    ValueError
        If the manifest has another version or was made from another plan.
    """
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported sampling manifest version {manifest.get('version')!r}"
        )
    current = plan.payload()
    if manifest.get("plan") != current or manifest.get("plan_fingerprint") != plan_fingerprint(current):
        raise ValueError(
            "Existing VIS-noise manifest does not match the current "
            f"stars.csv or frozen sampling inputs; {_REBUILD}"
        )
    release = str(manifest.get("source_release") or "")
    if release != plan.source_release:
        raise ValueError(
            "Existing VIS-noise manifest is frozen to release_name "
            f"{release!r}, not {plan.source_release!r}; {_REBUILD}"
        )
    return manifest


def new_manifest(plan: SamplingPlan) -> dict[str, Any]:
    """Choose the fields, asking the archive for the mosaics, and describe them in a new manifest."""
    payload = plan.payload()
    anchors, stars = plan.anchors()
    candidates = pointings.propose_positions(
        anchors, stars,
        samples_per_anchor=plan.samples_per_cluster,
        candidates_per_sample=plan.candidates_per_sample,
        jitter_radius_deg=plan.jitter_radius_deg,
        avoid_star_arcsec=plan.avoid_star_arcsec,
        minimum_sample_separation_arcmin=plan.minimum_sample_separation_arcmin,
        seed=plan.seed,
    )
    # The corners of the square field must lie inside the mosaic too.
    radius_deg = parent_cutout.containing_radius_deg(plan.cutout_size_vis_pixels)
    samples, rejections = pointings.assign_unique_parents(
        candidates,
        cutout_radius_deg=radius_deg,
        minimum_sample_separation_arcmin=plan.minimum_sample_separation_arcmin,
        parent_resolver=lambda ra, dec, radius: mosaics.covering_mosaics(
            ra, dec, radius, "VIS", release=plan.source_release),
    )
    return {
        "version": MANIFEST_VERSION,
        "kind": MANIFEST_KIND,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": plan.seed,
        "source_release": plan.source_release,
        "plan": payload,
        "plan_fingerprint": plan_fingerprint(payload),
        "archive": _archive_facts(plan),
        "support": {
            "stars_csv": payload["star_support_csv"],
            "stars_csv_sha256": payload["stars_csv_sha256"],
            "finite_q1_star_positions": len(stars),
            "role": "binary occupied-sky support; never a density weight",
            "cell_area_deg2": plan.support_cell_area_deg2,
            "q1_fields": [field.name for field in Q1_FIELDS],
        },
        "selection": {
            "method": "field-stratified equal-area spherical k-means medoids plus spherical jitter",
            "n_clusters": plan.n_clusters,
            "samples_per_cluster": plan.samples_per_cluster,
            "jitter_radius_deg": plan.jitter_radius_deg,
            "avoid_star_arcsec": plan.avoid_star_arcsec,
            "minimum_sample_separation_arcmin": plan.minimum_sample_separation_arcmin,
            "cutout_size_vis_pixels": plan.cutout_size_vis_pixels,
            "archive_request_half_side_deg":
                parent_cutout.cutout_side_arcsec(plan.cutout_size_vis_pixels) / 2.0 / 3600.0,
            "required_coverage_radius_deg": radius_deg,
            "rejections": rejections,
        },
        "anchors": anchors.to_dict("records"),
        "samples": samples,
    }


def _archive_facts(plan: SamplingPlan) -> dict[str, Any]:
    """What was asked of the archive, for a reader of the manifest."""
    return {
        "table": "sedm.mosaic_product",
        "instrument_name": "VIS",
        "technique": "IMAGE",
        "product_type": mosaics.MOSAIC_PRODUCT_TYPE,
        "requested_release_name": plan.source_release,
        "coverage_predicate": (
            "INTERSECTS(mosaic_product.fov, request_circle) TAP prefilter; "
            "client-side convex spherical half-space clearance proves "
            "the circumscribed cutout circle is contained"
        ),
        "one_primary_sample_per_parent": True,
        "auxiliary_products": {
            "science_image": True,
            "rms_map": False,
            "flag_map": False,
            "weight_map": False,
        },
        "auxiliary_caveat": (
            "Science-image-only MVP; source masks and robust statistics "
            "are data-derived, not official RMS/flag/weight products"
        ),
    }


def _is_done(sample: Mapping[str, Any]) -> bool:
    return sample.get("status") in {"written", "cached"}


def manifest_summary(manifest: Mapping[str, Any]) -> dict[str, int]:
    """Number of planned, completed and failed fields, and of mosaics with a completed one."""
    samples = list(manifest.get("samples") or [])
    completed = [sample for sample in samples if _is_done(sample)]
    return {
        "planned_samples": len(samples),
        "completed_samples": len(completed),
        "failed_samples": sum(sample.get("status") == "failed" for sample in samples),
        "independent_parent_count": len({
            str(sample.get("parent_id")) for sample in completed
            if sample.get("parent_id")
        }),
    }


def _size_tolerance(vis_pixels: int) -> tuple[int, int]:
    """How many pixels a cutout may lack, and how many it may have too many.

    A cutout is asked for by its angle, so it has more pixels where those of the mosaic are smaller than
    0.1 arcsec. Extra pixels do no harm, while missing ones are missing sky.
    """
    under = int(Config.Matching.DOWNLOAD_SIZE_TOL_PIXELS)
    return under, max(under, math.ceil(int(vis_pixels) * MAX_OVERSIZE_FRACTION))


def _size_fits(shape: Iterable[int], vis_pixels: int) -> bool:
    under, over = _size_tolerance(vis_pixels)
    sides = list(shape)
    return len(sides) == 2 and all(-under <= side - int(vis_pixels) <= over for side in sides)


def cached_shape(path: str, sample: Mapping[str, Any], *, vis_pixels: int) -> list[int] | None:
    """Image shape of a downloaded file, or None if it is missing, broken or of another sample."""
    if not os.path.isfile(path) or os.path.getsize(path) <= 0:
        return None
    parent = sample["parent"]
    expected = {
        "POS_ID": int(sample["sample_id"]),
        "VIS_PIX": int(vis_pixels),
        "PARENT": str(sample["parent_id"]),
        "RELEASE": str(parent["release_name"]),
        "MOSAIC_PRODUCT_OID": str(parent["mosaic_product_oid"]),
        "PRODTYPE": str(parent["product_type"]),
    }
    try:
        with fits.open(path, memmap=True) as hdul:
            hdul.verify("exception")
            header, image = image_hdu(hdul).header, image_hdu(hdul, "VIS").data
            if image is None or any(header.get(key) != value for key, value in expected.items()):
                return None
            if not (math.isclose(number(header, "RA"), float(sample["ra"]), abs_tol=1e-8)
                    and math.isclose(number(header, "DEC"), float(sample["dec"]), abs_tol=1e-8)):
                return None
            shape = [int(side) for side in image.shape]
    except (OSError, KeyError, IndexError, ValueError, VerifyError):
        return None
    return shape if _size_fits(shape, vis_pixels) else None


def _image_shape(path: str) -> list[int]:
    """Shape of the first image of a downloaded file; ValueError if it has none that can be read."""
    try:
        # The file is not verified: a raw product of Q1 can have a number as the name of its image, which
        # write_bundle replaces.
        with fits.open(path, memmap=True) as hdul:
            found = images(hdul)
    except (OSError, ValueError, VerifyError) as exc:
        raise ValueError(f"VIS parent cutout is unreadable: {type(exc).__name__}: {exc}") from exc
    if not found:
        raise ValueError("VIS parent cutout has no image data")
    return [int(side) for side in found[0][0].shape]


@dataclass(frozen=True)
class SampleResult:
    """How the download of one sample ended, as the manifest records it."""

    status: str
    error: str | None = None
    shape: list[int] | None = None


def download_sample(sample: Mapping[str, Any], *, vis_pixels: int, output_dir: str) -> SampleResult:
    """Download one planned field from its mosaic, unless its file is there already."""
    position = SkyPosition(int(sample["sample_id"]), float(sample["ra"]), float(sample["dec"]))
    target = bundle_path(output_dir, position.id)
    cached = cached_shape(target, sample, vis_pixels=vis_pixels)
    if cached is not None:
        return SampleResult("cached", shape=cached)
    with tempfile.TemporaryDirectory(
            prefix=f"vis_noise_{position.id:04d}_", ignore_cleanup_errors=True) as folder:
        raw_path = os.path.join(folder, "VIS.fits")
        try:
            shape = parent_cutout.download_parent_cutout(
                position.ra, position.dec, "VIS", vis_pixels, sample["parent"], raw_path, _image_shape)
        except RuntimeError as exc:
            return SampleResult("failed", str(exc))
        if not _size_fits(shape, vis_pixels):
            under, over = _size_tolerance(vis_pixels)
            return SampleResult("failed", (
                f"VIS cutout shape {tuple(shape)} differs from "
                f"{vis_pixels}; allowed undersize is {under}px "
                f"and oversize is {over}px"))
        write_bundle(target, position, vis_pixels=vis_pixels, band_files={"VIS": raw_path},
                     parent=sample["parent"])
    return SampleResult("written", shape=shape)


def _write_positions(manifest: Mapping[str, Any], path: str) -> None:
    """Write the fields as a catalog, which readers of sky positions expect beside the files."""
    pd.DataFrame([{
        "id": int(sample["sample_id"]),
        "ra": float(sample["ra"]),
        "dec": float(sample["dec"]),
        "magnitude": np.nan,
        "field": str(sample["field"]),
        "anchor_id": str(sample["anchor_id"]),
        "parent_id": str(sample["parent_id"]),
        "tile_index": str(sample["parent"]["tile_index"]),
    } for sample in manifest.get("samples", [])]).to_csv(path, index=False)


def _recheck_finished(samples: list[dict[str, Any]], *, vis_pixels: int, output_dir: str) -> int:
    """Check the file of every finished sample and plan the broken ones again; returns their number."""
    broken = 0
    for sample in filter(_is_done, samples):
        target = bundle_path(output_dir, int(sample["sample_id"]))
        shape = cached_shape(target, sample, vis_pixels=vis_pixels)
        if shape is None:
            sample["status"] = "planned"
            sample["error"] = "cached output missing, corrupt, or stale; scheduled again"
            broken += 1
        else:
            sample.update(status="cached", error=None, output_path=os.path.abspath(target),
                          actual_shape=shape)
    return broken


def download_samples(
    manifest: dict[str, Any], manifest_path: Path, *, output_dir: str, workers: int, reporter: Reporter,
) -> None:
    """Download every field of ``manifest`` that is not finished, and record each one in its file.

    Parameters
    ----------
    manifest : dict
        From :func:`new_manifest` or :func:`read_manifest`. Its samples are updated.
    manifest_path : Path
        File of the manifest, saved after every download.
    output_dir : str
        Folder of the images and the catalog of positions.
    workers : int
        Downloads at the same time. The archive fails often when several large cutouts are asked for at once.
    reporter : Reporter
        Receives the progress.

    Raises
    ------
    RuntimeError
        If the manifest has no samples.
    """
    os.makedirs(output_dir, exist_ok=True)
    _write_positions(manifest, os.path.join(output_dir, Config.EuclidSky.SKY_CATALOG_FILENAME))
    samples: list[dict[str, Any]] = list(manifest.get("samples") or [])
    if not samples:
        raise RuntimeError("No exact-coverage, unique-parent VIS samples were planned")
    vis_pixels = int(manifest["plan"]["cutout_size_vis_pixels"])
    broken = _recheck_finished(samples, vis_pixels=vis_pixels, output_dir=output_dir)
    if broken:
        reporter.warn(f"revalidating and re-downloading {broken} stale VIS samples")
        save_manifest(manifest_path, manifest)
    reporter.set_stage("downloading independent VIS parent samples")
    with ContextThreadPool(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(download_sample, sample, vis_pixels=vis_pixels, output_dir=output_dir): sample
                   for sample in samples if not _is_done(sample)}
        for future in concurrent.futures.as_completed(futures):
            sample = futures[future]
            sample_id = int(sample["sample_id"])
            try:
                result = future.result()
            except Exception as exc:  # the manifest keeps the error, and a later run tries again
                result = SampleResult("failed", f"{type(exc).__name__}: {exc}")
            sample["status"], sample["error"] = result.status, result.error
            sample["output_path"] = os.path.abspath(bundle_path(output_dir, sample_id))
            if result.shape is not None:
                sample["actual_shape"] = result.shape
            reporter.set_step(sum(map(_is_done, samples)), len(samples), f"VIS sample {sample_id}")
            save_manifest(manifest_path, manifest)
