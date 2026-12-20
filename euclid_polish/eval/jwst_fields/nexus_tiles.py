"""One tile of a NEXUS field: its Euclid images, their registration and the state of its SR."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.nddata.utils import NoOverlapError, PartialOverlapError

from euclid_polish.catalog import downloaded_fits
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import registration
from euclid_polish.eval.real_tiles import fits_images, nexus
from euclid_polish.eval.stored_models import model_list, model_specs
from euclid_polish.io import atomic
from euclid_polish.photometry import adu_per_s_to_electrons_factor, header_magzero


def tile_key(ra: float, dec: float) -> str:
    """Stable WCS-derived identity for one NEXUS/Euclid tile centre."""
    return f"{ra:.7f}:{dec:.7f}"


def tile_centre(wcs: Any, bounds: tuple[int, int, int, int]) -> tuple[float, float]:
    """Compute a source-tile centre without touching an existing JWST file."""
    x0, y0, x1, y1 = bounds
    centre = wcs.pixel_to_world((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2)
    return float(centre.ra.deg), float(centre.dec.deg)


def exact_vis_tile(
    path: Path, *, ra: float, dec: float,
) -> tuple[np.ndarray, Any, Any] | None:
    """Crop an archive VIS cutout onto the exact 255-pixel NEXUS tile grid.

    The Euclid cutout service rounds a radius request to whole pixels, so a
    255-pixel request comes back 256-257 pixels on a side. Keep the native
    VIS pixels and rewrite the file as the 255×255 grid centred on the tile;
    ``None`` when the cutout cannot contain that grid.
    """
    data, header, wcs, _ = fits_images.find_image(path)
    side = nexus.NEXUS_TILE_SIDE
    if data.shape == (side, side):
        return data, header, wcs
    try:
        cutout = Cutout2D(
            data, position=SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs"),
            size=(side, side), wcs=wcs, mode="strict",
        )
    except (NoOverlapError, PartialOverlapError, ValueError):
        return None
    tile = np.ascontiguousarray(cutout.data, dtype=np.float32)
    source_header = header.copy()
    # The archive grid uses a CD matrix; drop every linear-transform card so
    # the cropped WCS is written in one self-consistent form.
    for key in [key for key in source_header
                if re.fullmatch(r"(CD|PC)\d_\d|CDELT\d", key)]:
        del source_header[key]
    tile_header = fits_images.primary_image_header(
        source_header, cutout.wcs, path.name,
        "Euclid VIS archive cutout cropped to the exact NEXUS tile grid",
    )
    with atomic.temporary_sibling(path, ".fits") as temporary:
        fits.PrimaryHDU(tile, header=tile_header).writeto(
            temporary, overwrite=True, output_verify="silentfix",
        )
        os.replace(temporary, path)
    return tile, tile_header, cutout.wcs


def has_bands(directory: Path, tile: Mapping[str, Any], bands: Iterable[str]) -> bool:
    files = nexus.euclid_files(tile)
    return all(downloaded_fits.is_readable_fits(directory / files.get(band, "")) for band in bands)


def has_registered_lr(directory: Path, tile: Mapping[str, Any]) -> bool:
    path = tile.get("lr_file")
    return isinstance(path, str) and downloaded_fits.is_readable_fits(directory / path)


def cache_tile_lr(directory: Path, tile: dict[str, Any]) -> tuple[np.ndarray, Any]:
    """Register one cached NEXUS tile's four Euclid bands onto its VIS WCS."""
    source_index = int(tile.get("source_index", tile.get("index", 0)))
    lr_relative = str(tile.get("lr_file") or f"tiles/euclid_lr_vis_y_j_h_{source_index:04d}.fits")
    lr_path = directory / lr_relative
    if downloaded_fits.is_readable_fits(lr_path):
        with fits.open(lr_path, memmap=False) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0])
            data = np.asarray(primary.data, dtype=np.float32)
            header = primary.header.copy()
        if data.ndim == 3 and data.shape[0] == len(Config.LR_INPUT_BAND_NAMES):
            tile["lr_file"] = lr_relative
            return np.moveaxis(data, 0, -1), header
    files = nexus.euclid_files(tile)
    if not has_bands(directory, tile, Config.LR_INPUT_BAND_NAMES):
        raise RuntimeError("all four Euclid bands have not been cached for this tile")
    vis_data, vis_header, vis_wcs, _ = fits_images.find_image(directory / files["VIS"])
    bands: list[np.ndarray] = []
    for band_name in Config.LR_INPUT_BAND_NAMES:
        data, header, wcs, _ = fits_images.find_image(directory / files[band_name])
        registered = data if band_name == "VIS" else registration.align_to_target(
            data, wcs, vis_wcs, vis_data.shape,
        )
        if registered.shape != vis_data.shape or not fits_images.has_signal(registered):
            raise RuntimeError(f"{band_name} cannot be registered onto the VIS tile")
        if not np.all(np.isfinite(registered)):
            raise RuntimeError(f"{band_name} does not fully cover the VIS tile")
        band = Config.get_band(band_name)
        bands.append(registered * adu_per_s_to_electrons_factor(
            header_magzero(header, source=f"{band_name} tile"), band,
        ))
    cube = np.stack(bands, axis=-1).astype(np.float32)
    header = fits_images.primary_image_header(vis_header, vis_wcs, Path(files["VIS"]).name,
                                   "NEXUS Euclid VIS+Y+J+H registered input tile")
    header["BANDS"] = (",".join(Config.LR_INPUT_BAND_NAMES), "input channel order")
    header["REGWCS"] = ("VIS", "all Euclid input bands registered to VIS WCS")
    fits.PrimaryHDU(np.moveaxis(cube, -1, 0), header=header).writeto(
        lr_path, overwrite=True, output_verify="silentfix",
    )
    tile["lr_file"] = lr_relative
    tile["lr_metadata"] = fits_images.pixel_metadata(cube[..., 0], vis_wcs, header)
    return cube, header


def spec_identity(spec: model_list.ModelSpec) -> dict[str, Any]:
    """The persistent identity a cached SR records for ``spec``: its kind, its
    fingerprint and the fingerprints of the checkpoints it runs, under the
    keys of the manifest format."""
    return {
        "combiner_kind": spec.kind,
        "combiner_fingerprint": spec.fingerprint,
        "member_fingerprints": [str(fp) for fp in spec.member_fingerprints],
    }


def production_identity() -> dict[str, Any] | None:
    """The production model's persistent identity, or ``None`` when it cannot run."""
    try:
        spec = model_list.resolve_spec(model_specs.SPEC_PRODUCTION)
    except KeyError:
        return None
    return spec_identity(spec) if spec.available else None


def sr_is_current(
    directory: Path,
    tile: Mapping[str, Any],
    identity: Mapping[str, Any] | None,
) -> bool:
    """Whether one readable SR was made by the model of ``identity``."""
    if identity is None:
        return False
    inference = tile.get("inference")
    if not isinstance(inference, Mapping):
        return False
    files = inference.get("files")
    source = files.get("starfull") if isinstance(files, Mapping) else None
    return (
        isinstance(source, str)
        and downloaded_fits.is_readable_fits(directory / source)
        and all(inference.get(key) == value
                for key, value in identity.items())
    )
