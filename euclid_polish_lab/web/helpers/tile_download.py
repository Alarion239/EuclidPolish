"""Downloading a 25.6" tile anywhere in the Euclid Q1 footprint (Sky › Targets and Sky › Atlas)."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.instrument import EUCLID
from euclid_polish_lab.catalog import downloaded_fits, q1_cutouts
from euclid_polish_lab.eval.jwst_fields import registration
from euclid_polish_lab.eval.jwst_fields.band_cube import in_electrons
from euclid_polish_lab.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish_lab.eval.real_tiles import cached_tiles, fits_images, headers, listing, tile_entry
from euclid_polish_lab.io import archive_values
from euclid_polish_lab.io import atomic as atomic_files
from euclid_polish_lab.sky.observation.q1_fields import q1_field_for

#: Pixels downloaded beyond each edge of the tile, for the registration.
TILE_PADDING = 8
TILE_SIZE_ARCSEC = cached_tiles.TILE_SIDE * EUCLID.lr_scale_arcsec


def _vis_grid(path: Path, ra: float, dec: float, side: int) -> SkyImage:
    try:
        return registration.centered_grid(
            SkyImage.read(path), ra=ra, dec=dec, side=side, source_name=path.name,
            history=f"Euclid VIS archive cutout cropped to the {side}x{side} grid")
    except registration.GridOutsideImageError as exc:
        raise RuntimeError(f"VIS cutout cannot hold the {side}² grid: {exc}") from exc


def _registered_cube(raw_files: Mapping[str, Path], vis: SkyImage) -> np.ndarray:
    """The bands ``(H, W, 4)`` in electrons, each sampled on the VIS grid."""
    planes: list[np.ndarray] = []
    for band_name, path in raw_files.items():
        image = SkyImage.read(path)
        registered = vis.data if band_name == "VIS" else registration.align_to_target(
            image.data, image.wcs, vis.wcs, (vis.data.shape[0], vis.data.shape[1]))
        if not fits_images.has_signal(registered):
            raise RuntimeError(f"{band_name} has no usable pixels at this position")
        if not np.all(np.isfinite(registered)):
            raise RuntimeError(f"{band_name} does not fully cover the {TILE_SIZE_ARCSEC:.1f}″ tile")
        planes.append(in_electrons(registered, image.header, band_name))
    return np.stack(planes, axis=-1).astype(np.float32)


def cache_tile(ra: float, dec: float, *,
               progress: Progress | None = None,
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
    tick = progress or no_progress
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
    vis = _vis_grid(raw_dir / "VIS.fits", ra, dec, cached_tiles.TILE_SIDE)
    cube = _registered_cube({name: directory / path for name, path in raw_files.items()}, vis)
    header = vis.header.copy()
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
        "polygon": headers.grid_footprint(vis.wcs, vis.data.shape),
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
