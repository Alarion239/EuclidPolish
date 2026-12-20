"""Downloading a 25.6" tile anywhere in the Euclid Q1 footprint (Sky › Cache a tile)."""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.nddata.utils import NoOverlapError, PartialOverlapError
from astropy.wcs import WCS

from euclid_polish.catalog import downloaded_fits, q1_cutouts
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import registration
from euclid_polish.eval.real_tiles import cached_tiles, fits_images, headers, listing, tile_entry
from euclid_polish.io import archive_values
from euclid_polish.io import atomic as atomic_files
from euclid_polish.photometry import adu_per_s_to_electrons_factor, header_magzero
from euclid_polish.sky.observation.q1_fields import q1_field_for

#: Pixels downloaded beyond each edge of the tile, for the registration.
TILE_PADDING = 8
TILE_SIZE_ARCSEC = cached_tiles.TILE_SIDE * float(Config.VIS_PIXEL_SCALE_ARCSEC)


def _vis_grid(path: Path, ra: float, dec: float, side: int) -> tuple[np.ndarray, fits.Header, WCS]:
    data, header, wcs, _name = fits_images.find_image(path)
    try:
        cutout = Cutout2D(data, position=SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs"),
                          size=(side, side), wcs=wcs, mode="strict")
    except (NoOverlapError, PartialOverlapError, ValueError) as exc:
        raise RuntimeError(f"VIS cutout cannot hold the {side}² grid: {exc}") from exc
    if cutout.wcs is None:
        raise RuntimeError(f"{path.name} has no sky coordinates")
    source = header.copy()
    for key in [key for key in source if re.fullmatch(r"(CD|PC)\d_\d|CDELT\d", key)]:
        del source[key]
    tile_header = fits_images.primary_image_header(
        source, cutout.wcs, path.name, f"Euclid VIS archive cutout cropped to the {side}x{side} grid")
    return np.ascontiguousarray(cutout.data, np.float32), tile_header, cutout.wcs


def cache_tile(ra: float, dec: float, *,
               progress: Callable[[int, int, str], None] | None = None,
               label: str | None = None, group: str | None = None) -> dict[str, Any]:
    """Cache a 25.6″ four-band real tile at ``(ra, dec)``.

    Q1 coverage is checked first against the committed MER polygons; each
    band comes from the tile whose polygon contains the point
    (:func:`q1_cutouts.fetch_q1_cutout`, guard-banded by 8 px), VIS is cropped
    to the exact 256² grid centred on the position and Y/J/H are registered
    onto its WCS (the NEXUS tile machinery), all in electrons (MAGZERO).
    Writes ``lr_e.npy`` (256, 256, 4) float32, ``lr.fits`` (4, 256, 256) with
    the VIS celestial WCS, ``raw/<band>.fits`` and ``manifest.json``. Raw
    bands already on disk are reused. ``label`` names the tile in listings
    (default: its position) and ``group`` tags a batch (e.g. a catalogue).
    """
    ra, dec = float(ra) % 360.0, float(dec)
    q1_tile = q1_cutouts.choose_q1_tile(ra, dec, TILE_SIZE_ARCSEC)
    if q1_tile is None:
        raise ValueError(f"({ra:.5f}, {dec:+.5f}) is outside the Euclid Q1 footprint")
    identifier = cached_tiles.real_tile_id(ra, dec)
    directory = cached_tiles.tiles_root() / identifier
    raw_dir = directory / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    total = len(tile_entry.BAND_NAMES) + 2
    tick = progress or (lambda *_a: None)
    raw_files: dict[str, str] = {}
    for index, band_name in enumerate(tile_entry.BAND_NAMES):
        path = raw_dir / f"{band_name}.fits"
        raw_files[band_name] = str(path.relative_to(directory))
        if downloaded_fits.is_readable_fits(path):
            tick(index, total, f"reusing Euclid {band_name}")
            continue
        tick(index, total, f"downloading Euclid {band_name} (tile {q1_tile.tile})")
        ok, error = q1_cutouts.fetch_q1_cutout(
            ra=ra, dec=dec, band_name=band_name, output_file=str(path),
            cutout_size_vis_pixels=cached_tiles.TILE_SIDE + TILE_PADDING)
        if not ok or not downloaded_fits.is_readable_fits(path):
            with contextlib.suppress(OSError):
                path.unlink()
            raise RuntimeError(f"{band_name} cutout unavailable: {error or 'unreadable file'}")
    tick(len(tile_entry.BAND_NAMES), total, "registering NISP onto the VIS grid")
    vis_data, vis_header, vis_wcs = _vis_grid(raw_dir / "VIS.fits", ra, dec, cached_tiles.TILE_SIDE)
    planes: list[np.ndarray] = []
    for band_name in tile_entry.BAND_NAMES:
        path = raw_dir / f"{band_name}.fits"
        data, header, wcs, _name = fits_images.find_image(path)
        registered = vis_data if band_name == "VIS" else registration.align_to_target(
            data, wcs, vis_wcs, vis_data.shape)
        if not fits_images.has_signal(registered):
            raise RuntimeError(f"{band_name} has no usable pixels at this position")
        if not np.all(np.isfinite(registered)):
            raise RuntimeError(f"{band_name} does not fully cover the {TILE_SIZE_ARCSEC:.1f}″ tile")
        planes.append(registered * adu_per_s_to_electrons_factor(
            header_magzero(header, source=f"{band_name} tile"), Config.get_band(band_name)))
    cube = np.stack(planes, axis=-1).astype(np.float32)
    header = vis_header.copy()
    header["BANDS"] = (",".join(tile_entry.BAND_NAMES), "input channel order")
    header["REGWCS"] = ("VIS", "all Euclid input bands registered to VIS WCS")
    header["BUNIT"] = ("electron", "stack electrons per LR pixel")
    header["Q1TILE"] = (q1_tile.tile, "Q1 MER tile containing the position")
    with atomic_files.temporary_sibling(directory / "lr.fits", ".fits") as temporary:
        fits.PrimaryHDU(np.moveaxis(cube, -1, 0), header=header).writeto(
            temporary, overwrite=True, output_verify="silentfix")
        os.replace(temporary, directory / "lr.fits")
    with atomic_files.temporary_sibling(directory / "lr_e.npy", ".npy") as temporary_npy:
        np.save(temporary_npy, cube)
        os.replace(temporary_npy, directory / "lr_e.npy")
    manifest = {
        "id": identifier, "source": "tile", "ra": ra, "dec": dec,
        "field": q1_field_for(ra, dec), "euclid_tile_index": q1_tile.tile,
        "size_arcsec": TILE_SIZE_ARCSEC, "shape": [int(v) for v in cube.shape],
        "bands": list(tile_entry.BAND_NAMES), "unit": "e-",
        "polygon": headers.grid_footprint(vis_wcs, vis_data.shape),
        "created": datetime.now(UTC).isoformat(),
        "files": {"lr_npy": "lr_e.npy", "lr_fits": "lr.fits", "raw": raw_files},
        "registration": {"reference_band": "VIS", "method": "bilinear WCS sampling",
                         "source_padding_vis_pixels": TILE_PADDING},
    }
    if label:
        manifest["label"] = str(label)
    if group:
        manifest["group"] = str(group)
    archive_values.write_json(directory / "manifest.json", manifest)
    listing.invalidate("tile")
    tick(total, total, f"cached real tile {identifier}")
    return manifest
