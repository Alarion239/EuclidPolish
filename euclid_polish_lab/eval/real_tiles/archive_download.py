"""Downloading the archive fields, one VIS pointing after the other.

A pointing needs one new cutout per NISP band, and its five fields are cut out of them and of the VIS image
that is there already. The manifest is saved after every pointing, so that a stopped run goes on there.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from astropy.io import fits
from astropy.io.fits.verify import VerifyError

from euclid_polish.io.checksums import file_sha256
from euclid_polish.io.fits_values import image_hdu, number
from euclid_polish.observability.reporter import Reporter
from euclid_polish_lab.catalog.sky_fields.parent_cutout import download_parent_cutout
from euclid_polish_lab.catalog.sky_fields.vis_samples import save_manifest
from euclid_polish_lab.eval.real_tiles.archive_bundle import (
    check_field_bundle,
    field_bundle_path,
    write_field_bundle,
)
from euclid_polish_lab.eval.real_tiles.archive_crops import BandImage, aligned_crops, read_band_image
from euclid_polish_lab.eval.real_tiles.archive_manifest import (
    BAND_NAMES,
    COMPLETE_STATUSES,
    compute_collection_fingerprint,
)
from euclid_polish_lab.eval.real_tiles.archive_plan import (
    PARENT_DOWNLOAD_VIS_PIXELS,
    VisPointing,
    VisSampling,
    band_parents,
)

__all__ = ["download_fields", "prepare_samples"]

#: Marks a sample whose old file stays readable until a forced download has replaced it.
_REDOWNLOAD = "redownload_required"


def download_fields(
    manifest: dict[str, Any], manifest_path: Path, sampling: VisSampling, *,
    output_dir: str, force_redownload: bool, reporter: Reporter,
) -> None:
    """Download every archive field that has no good file yet, and record each pointing in the manifest.

    A pointing that fails is reported and recorded, and the next run tries it again.

    Parameters
    ----------
    manifest : dict
        From :func:`.archive_plan.new_manifest` or :func:`.archive_plan.resume_manifest`; it is updated.
    manifest_path : Path
        File of the manifest.
    sampling : VisSampling
        The pointings.
    output_dir : str
        Folder of the images.
    force_redownload : bool
        Replace the good files too.
    reporter : Reporter
        Receives the progress.

    Raises
    ------
    RuntimeError
        If the manifest of the pointings changed during the download.
    """
    samples: list[dict[str, Any]] = list(manifest["samples"])
    prepare_samples(samples, output_dir=output_dir, plan_fingerprint=manifest["plan_fingerprint"],
                    force_redownload=force_redownload)
    _save(manifest_path, manifest)
    reporter.set_step(_count_done(samples), len(samples), "validated cached archive fields")
    reporter.set_stage("downloading parent-batched matched archive fields")
    for pointing in sampling.pointings:
        group = [sample for sample in samples if int(sample["source_sample_id"]) == pointing.sample_id]
        pending = [sample for sample in group if sample["status"] != "cached"]
        if not pending:
            continue
        try:
            images = _pointing_images(pointing, group, sampling)
            # All tiles are cut before the first one is written: a pointing fails as a whole.
            crops = [aligned_crops(images, ra=float(sample["ra"]), dec=float(sample["dec"]))
                     for sample in pending]
            for sample, bands in zip(pending, crops, strict=True):
                _write_sample(sample, bands, output_dir)
                reporter.set_step(_count_done(samples), len(samples),
                                  f"archive field {int(sample['sample_id']):04d}")
        except Exception as exc:  # the manifest keeps the error, and a later run tries again
            error = f"{type(exc).__name__}: {exc}"
            reporter.warn(f"source VIS sample {pointing.sample_id}: {error}")
            for sample in pending:
                if sample.get("status") != "written":
                    sample["status"], sample["error"] = "failed", error
        finally:
            _save(manifest_path, manifest)
    if file_sha256(sampling.path) != sampling.sha256:
        raise RuntimeError("Source VIS sampling manifest changed during acquisition")


def _save(path: Path, manifest: dict[str, Any]) -> None:
    manifest["collection_fingerprint"] = compute_collection_fingerprint(manifest)
    save_manifest(path, manifest)


def _count_done(samples: list[dict[str, Any]]) -> int:
    return sum(sample["status"] in {"cached", "written"} for sample in samples)


def _reset(sample: dict[str, Any]) -> None:
    """Plan a sample again although its file may be good."""
    sample.update(status="planned", error=None, output_path=None, bands={})
    sample.pop("bundle_sha256", None)
    sample[_REDOWNLOAD] = True


def prepare_samples(
    samples: list[dict[str, Any]], *, output_dir: str, plan_fingerprint: str, force_redownload: bool,
) -> None:
    """Mark the samples whose file is there and good as ``cached`` and all others as ``planned``.

    Parameters
    ----------
    samples : list of dict
        The samples of the manifest, which are updated.
    output_dir : str
        Folder of the images.
    plan_fingerprint : str
        Checksum of the plan, which the files must name.
    force_redownload : bool
        Plan every sample again. A forced download that was stopped goes on in the next run: until a file
        is replaced, the old one is not accepted.
    """
    for sample in samples:
        sample["plan_fingerprint"] = plan_fingerprint
        if force_redownload or sample.get(_REDOWNLOAD) is True:
            _reset(sample)
            continue
        target = field_bundle_path(output_dir, int(sample["sample_id"]))
        try:
            record = check_field_bundle(target, sample)
            recorded_sha256 = str(sample.get("bundle_sha256") or "")
            if recorded_sha256 and recorded_sha256 != record["bundle_sha256"]:
                raise ValueError("bundle SHA256 disagrees with manifest")
        except ValueError:
            if str(sample.get("status") or "").lower() in COMPLETE_STATUSES:
                sample["error"] = "cached output missing, corrupt, or stale"
            sample["status"] = "planned"
            sample.pop("bundle_sha256", None)
        else:
            sample.update(record, status="cached", error=None, output_path=os.path.abspath(target))


def _pointing_images(
    pointing: VisPointing, group: list[dict[str, Any]], sampling: VisSampling,
) -> dict[str, BandImage]:
    """The images of the four bands around a pointing, three of them downloaded.

    The mosaics are asked for once and kept in ``group``, the samples of the pointing.
    """
    parents = group[0].get("archive_parents")
    if not isinstance(parents, Mapping) or set(parents) != set(BAND_NAMES):
        parents = band_parents(pointing, sampling.release)
    parents = {band_name: dict(parents[band_name]) for band_name in BAND_NAMES}
    for sample in group:
        sample["archive_parents"] = parents
    images = {"VIS": _vis_image(sampling.bundle_path(pointing), pointing, sampling.release)}
    with tempfile.TemporaryDirectory(
            prefix=f"archive_parent_{pointing.sample_id:04d}_", ignore_cleanup_errors=True) as folder:
        for band_name in BAND_NAMES[1:]:
            images[band_name] = download_parent_cutout(
                pointing.ra, pointing.dec, band_name, PARENT_DOWNLOAD_VIS_PIXELS, parents[band_name],
                str(Path(folder) / f"{band_name}.fits"),
                lambda path, band_name=band_name: read_band_image(Path(path), band_name))
    return images


def _vis_image(path: Path, pointing: VisPointing, release: str) -> BandImage:
    """The VIS image of a pointing; ValueError if the file belongs to another one."""
    if not path.is_file():
        raise ValueError(f"Source VIS bundle is unavailable: {path}")
    try:
        with fits.open(path, memmap=False) as hdul:
            primary = image_hdu(hdul).header
            if int(number(primary, "POS_ID", -1)) != pointing.sample_id:
                raise ValueError("POS_ID disagrees with source manifest")
            if str(primary.get("PARENT") or "") != pointing.parent_id:
                raise ValueError("PARENT disagrees with source manifest")
            if str(primary.get("RELEASE") or "").strip() != release:
                raise ValueError("RELEASE disagrees with source manifest")
            if not (math.isclose(number(primary, "RA"), pointing.ra, abs_tol=1e-8)
                    and math.isclose(number(primary, "DEC"), pointing.dec, abs_tol=1e-8)):
                raise ValueError("RA/DEC disagree with source manifest")
    except (OSError, KeyError, ValueError, VerifyError) as exc:
        raise ValueError(f"Invalid source VIS bundle {path}: {exc}") from exc
    return read_band_image(path, "VIS")


def _write_sample(sample: dict[str, Any], crops: Mapping[str, BandImage], output_dir: str) -> None:
    """Write the file of one sample and record it."""
    target = field_bundle_path(output_dir, int(sample["sample_id"]))
    sample.update(write_field_bundle(target, sample, crops), status="written", error=None,
                  output_path=os.path.abspath(target))
    sample.pop(_REDOWNLOAD, None)
