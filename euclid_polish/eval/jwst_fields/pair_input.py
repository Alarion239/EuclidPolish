"""The four-band Euclid input of a saved pair."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from euclid_polish.catalog import downloaded_fits, q1_cutouts
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import registration
from euclid_polish.eval.real_tiles import fits_images, pairs
from euclid_polish.io.archive_values import number_of, safe_name, write_json
from euclid_polish.photometry import adu_per_s_to_electrons_factor, header_magzero


def _saved_pair_manifest(identifier: str) -> tuple[Path, dict[str, Any]]:
    pair_dir = pairs.pair_root() / safe_name(identifier)
    try:
        manifest = json.loads((pair_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("saved JWST × Euclid field not found") from exc
    if not isinstance(manifest, dict) or not pairs.pair_is_usable(pair_dir, manifest):
        raise RuntimeError("saved JWST × Euclid field is incomplete or invalid")
    return pair_dir, manifest


def pair_lr_input(
    identifier: str, *, progress: Any | None = None,
) -> tuple[np.ndarray, Any, dict[str, Any]]:
    """The four-band LR input ``(H, W, 4)`` electrons of a saved pair, on the
    VIS native grid of the pair's footprint (NISP registered onto it).

    Cached as ``starfull_inference/euclid_lr_vis_y_j_h.fits``; the raw
    guard-banded band cutouts come from the containing Q1 tile
    (:func:`fetch_q1_cutout`) and are reused when present. Returns
    ``(cube, VIS header, manifest)`` and records ``lr_input`` in the manifest.
    JWST is deliberately absent from the model input: it stays a native-grid
    reference image.
    """
    pair_dir, manifest = _saved_pair_manifest(identifier)
    manifest_file = pair_dir / "manifest.json"
    ra = number_of(manifest.get("ra_deg"))
    dec = number_of(manifest.get("dec_deg"))
    size_arcsec = number_of(manifest.get("size_arcsec"))
    if ra is None or dec is None or size_arcsec is None:
        raise RuntimeError("saved field has no usable sky coordinate or angular size")
    inference_dir = pair_dir / "starfull_inference"
    lr_path = inference_dir / "euclid_lr_vis_y_j_h.fits"
    if downloaded_fits.is_readable_fits(lr_path):
        with fits.open(lr_path, memmap=False) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0])
            data = np.asarray(primary.data, np.float32)
            header = primary.header.copy()
        if data.ndim == 3 and data.shape[0] == len(Config.LR_INPUT_BAND_NAMES):
            return np.moveaxis(data, 0, -1), header, manifest
    raw_dir = inference_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    side = max(1, int(round(size_arcsec / Config.VIS_PIXEL_SCALE_ARCSEC)))
    # Request extra source pixels for every band.  Y/J/H are re-sampled to
    # the VIS WCS below; without this guard band a sub-pixel WCS offset leaves
    # an otherwise avoidable NaN rim around the model input.
    registration_padding = 8
    source_side = side + registration_padding
    padded_size_arcsec = source_side * float(Config.VIS_PIXEL_SCALE_ARCSEC)
    coordinate = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    bands: list[np.ndarray] = []
    vis_header = None
    vis_data = None
    vis_wcs = None
    for index, band_name in enumerate(Config.LR_INPUT_BAND_NAMES):
        raw_path = raw_dir / f"{band_name}_padded.fits"
        if not downloaded_fits.is_readable_fits(raw_path):
            if progress:
                progress(index + 1, 5, f"downloading Euclid {band_name} input")
            ok, error = q1_cutouts.fetch_q1_cutout(
                ra=ra, dec=dec, band_name=band_name, output_file=str(raw_path),
                cutout_size_vis_pixels=source_side,
            )
            if not ok:
                raise RuntimeError(f"{band_name} input unavailable: {error}")
        elif progress:
            progress(index + 1, 5, f"reusing Euclid {band_name} input")
        data, header, wcs, _ = fits_images.find_image(raw_path)
        if band_name == "VIS":
            registered, registered_wcs = registration.native_sky_cutout(
                data, wcs, coordinate, size_arcsec,
            )
            vis_data, vis_wcs = registered, registered_wcs
        else:
            if vis_data is None or vis_wcs is None:
                raise RuntimeError("VIS must be available before registering Euclid NISP bands")
            source_data, source_wcs = registration.native_sky_cutout(
                data, wcs, coordinate, padded_size_arcsec,
            )
            registered = registration.align_to_target(
                source_data, source_wcs, vis_wcs, vis_data.shape,
            )
            registered_wcs = vis_wcs
        if registered.shape != (side, side):
            raise RuntimeError(
                f"{band_name} registered input has shape {registered.shape}; expected {(side, side)}"
            )
        if not fits_images.has_signal(registered):
            raise RuntimeError(f"{band_name} input has no usable pixels at the selected field")
        if not np.all(np.isfinite(registered)):
            raise RuntimeError(
                f"{band_name} cannot be registered fully onto the VIS footprint; "
                "archive coverage is incomplete"
            )
        band = Config.get_band(band_name)
        bands.append(registered * adu_per_s_to_electrons_factor(
            header_magzero(header, source=f"{band_name} tile"), band,
        ))
        if band_name == "VIS":
            vis_header = fits_images.primary_image_header(
                header, registered_wcs, raw_path.name, "Euclid STARFULL VIS reference input cutout",
            )
    if vis_header is None:
        raise RuntimeError("VIS header missing from STARFULL input")
    lr_cube = np.stack(bands, axis=-1).astype(np.float32)
    vis_header["BANDS"] = (",".join(Config.LR_INPUT_BAND_NAMES), "input channel order")
    vis_header["REGWCS"] = ("VIS", "all Euclid input bands registered to VIS WCS")
    vis_header["BUNIT"] = ("electron", "stack electrons per LR pixel")
    vis_header.add_history(
        "Y_E, J_E, and H_E sampled bilinearly onto the VIS native WCS before STARFULL inference",
    )
    fits.PrimaryHDU(np.moveaxis(lr_cube, -1, 0), header=vis_header).writeto(
        lr_path, overwrite=True, output_verify="silentfix",
    )
    q1_tile = q1_cutouts.choose_q1_tile(ra, dec, float(size_arcsec))
    manifest["lr_input"] = {
        "file": str(lr_path.relative_to(pair_dir)),
        "reference_band": "VIS",
        "method": "bilinear WCS sampling",
        "source_padding_vis_pixels": registration_padding,
        "euclid_tile_index": q1_tile.tile if q1_tile is not None else None,
        "shape": [int(value) for value in lr_cube.shape],
    }
    write_json(manifest_file, manifest)
    return lr_cube, vis_header, manifest
