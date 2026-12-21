"""The four-band Euclid input of a saved pair."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish_lab.catalog import downloaded_fits, q1_cutouts
from euclid_polish_lab.eval.jwst_fields import registration
from euclid_polish_lab.eval.jwst_fields.band_cube import in_electrons, read_band_cube
from euclid_polish_lab.eval.jwst_fields.pair_folder import usable_manifest
from euclid_polish_lab.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish_lab.eval.real_tiles import fits_images, pairs
from euclid_polish_lab.io.archive_values import number_of, safe_name, write_json

#: Extra source pixels requested for every band. Y/J/H are sampled on the VIS grid, and without this guard
#: band a sub-pixel WCS offset leaves an avoidable NaN rim around the model input.
REGISTRATION_PADDING = 8


@dataclass(frozen=True)
class _PairBox:
    """The box of a saved pair on the sky."""

    ra: float
    dec: float
    size_arcsec: float

    @classmethod
    def of(cls, manifest: dict[str, Any]) -> _PairBox:
        ra, dec, size = (number_of(manifest.get(key)) for key in ("ra_deg", "dec_deg", "size_arcsec"))
        if ra is None or dec is None or size is None:
            raise RuntimeError("saved field has no usable sky coordinate or angular size")
        return cls(ra, dec, size)

    @property
    def side(self) -> int:
        """Side of the box in VIS pixels."""
        return max(1, int(round(self.size_arcsec / Config.VIS_PIXEL_SCALE_ARCSEC)))

    @property
    def source_side(self) -> int:
        return self.side + REGISTRATION_PADDING

    def cut(self, image: SkyImage, size_arcsec: float) -> SkyImage:
        """``image`` on its own pixel grid, cropped to ``size_arcsec`` around the center of the box."""
        coordinate = SkyCoord(ra=self.ra, dec=self.dec, unit="deg", frame="icrs")
        data, wcs = registration.native_sky_cutout(image.data, image.wcs, coordinate, size_arcsec)
        return SkyImage(data, image.header, wcs)


def _saved_pair(identifier: str) -> tuple[Path, dict[str, Any]]:
    directory = pairs.pair_root() / safe_name(identifier)
    if not (directory / "manifest.json").is_file():
        raise RuntimeError("saved JWST × Euclid field not found")
    manifest = usable_manifest(directory)
    if manifest is None:
        raise RuntimeError("saved JWST × Euclid field is incomplete or invalid")
    return directory, manifest


def _archive_band(box: _PairBox, band_name: str, path: Path, step: int, tick: Progress) -> SkyImage:
    """One guard-banded archive cutout; the file of an earlier run is used again."""
    if downloaded_fits.is_readable_fits(path):
        tick(step, 5, f"reusing Euclid {band_name} input")
    else:
        tick(step, 5, f"downloading Euclid {band_name} input")
        ok, error = q1_cutouts.fetch_q1_cutout(
            ra=box.ra, dec=box.dec, band_name=band_name, output_file=str(path),
            cutout_size_vis_pixels=box.source_side)
        if not ok:
            raise RuntimeError(f"{band_name} input unavailable: {error}")
    return SkyImage.read(path)


def _check_registered(plane: np.ndarray, band_name: str, side: int) -> None:
    if plane.shape != (side, side):
        raise RuntimeError(f"{band_name} registered input has shape {plane.shape}; expected {(side, side)}")
    if not fits_images.has_signal(plane):
        raise RuntimeError(f"{band_name} input has no usable pixels at the selected field")
    if not np.all(np.isfinite(plane)):
        raise RuntimeError(f"{band_name} cannot be registered fully onto the VIS footprint; "
                           "archive coverage is incomplete")


def _registered_cube(box: _PairBox, raw_dir: Path, tick: Progress) -> tuple[np.ndarray, fits.Header]:
    """The four bands in electrons on the VIS grid of the box, with the header of that grid."""
    vis_name, *nisp_names = Config.LR_INPUT_BAND_NAMES
    vis_path = raw_dir / f"{vis_name}_padded.fits"
    vis = box.cut(_archive_band(box, vis_name, vis_path, 1, tick), box.size_arcsec)
    _check_registered(vis.data, vis_name, box.side)
    planes = [in_electrons(vis.data, vis.header, vis_name)]
    padded_size_arcsec = box.source_side * float(Config.VIS_PIXEL_SCALE_ARCSEC)
    for step, band_name in enumerate(nisp_names, start=2):
        image = _archive_band(box, band_name, raw_dir / f"{band_name}_padded.fits", step, tick)
        source = box.cut(image, padded_size_arcsec)
        plane = registration.align_to_target(source.data, source.wcs, vis.wcs, (box.side, box.side))
        _check_registered(plane, band_name, box.side)
        planes.append(in_electrons(plane, image.header, band_name))
    header = fits_images.primary_image_header(
        vis.header, vis.wcs, vis_path.name, "Euclid STARFULL VIS reference input cutout")
    header["BANDS"] = (",".join(Config.LR_INPUT_BAND_NAMES), "input channel order")
    header["REGWCS"] = ("VIS", "all Euclid input bands registered to VIS WCS")
    header["BUNIT"] = ("electron", "stack electrons per LR pixel")
    header.add_history(
        "Y_E, J_E, and H_E sampled bilinearly onto the VIS native WCS before STARFULL inference",
    )
    return np.stack(planes, axis=-1).astype(np.float32), header


def pair_lr_input(
    identifier: str, *, progress: Progress | None = None,
) -> tuple[np.ndarray, fits.Header, dict[str, Any]]:
    """The four-band LR input ``(H, W, 4)`` electrons of a saved pair, on the VIS native grid of the pair's
    footprint (NISP registered onto it).

    Cached as ``starfull_inference/euclid_lr_vis_y_j_h.fits``; the raw guard-banded band cutouts come from the
    containing Q1 tile (:func:`.q1_cutouts.fetch_q1_cutout`) and are reused when present. Returns
    ``(cube, VIS header, manifest)`` and records ``lr_input`` in the manifest. JWST is deliberately absent
    from the model input: it stays a native-grid reference image.
    """
    pair_dir, manifest = _saved_pair(identifier)
    box = _PairBox.of(manifest)
    inference_dir = pair_dir / "starfull_inference"
    lr_path = inference_dir / "euclid_lr_vis_y_j_h.fits"
    saved = read_band_cube(lr_path)
    if saved is not None:
        return *saved, manifest
    raw_dir = inference_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cube, header = _registered_cube(box, raw_dir, progress or no_progress)
    fits.PrimaryHDU(np.moveaxis(cube, -1, 0), header=header).writeto(
        lr_path, overwrite=True, output_verify="silentfix",
    )
    q1_tile = q1_cutouts.choose_q1_tile(box.ra, box.dec, box.size_arcsec)
    manifest["lr_input"] = {
        "file": str(lr_path.relative_to(pair_dir)),
        "reference_band": "VIS",
        "method": "bilinear WCS sampling",
        "source_padding_vis_pixels": REGISTRATION_PADDING,
        "euclid_tile_index": q1_tile.tile if q1_tile is not None else None,
        "shape": [int(value) for value in cube.shape],
    }
    write_json(pair_dir / "manifest.json", manifest)
    return cube, header, manifest
