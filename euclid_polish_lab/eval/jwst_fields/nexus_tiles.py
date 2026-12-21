"""One tile of a NEXUS field: its Euclid images, their registration and the state of its SR."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish_lab.catalog import downloaded_fits
from euclid_polish_lab.eval.jwst_fields import registration
from euclid_polish_lab.eval.jwst_fields.band_cube import in_electrons, read_band_cube
from euclid_polish_lab.eval.jwst_fields.sky_image import SkyImage
from euclid_polish_lab.eval.real_tiles import fits_images, nexus
from euclid_polish_lab.eval.stored_models import model_list, model_specs
from euclid_polish_lab.io import atomic


def tile_key(ra: float, dec: float) -> str:
    """Stable WCS-derived identity for one NEXUS/Euclid tile center."""
    return f"{ra:.7f}:{dec:.7f}"


def tile_centre(wcs: WCS, bounds: tuple[int, int, int, int]) -> tuple[float, float]:
    """Compute a source-tile center without touching an existing JWST file."""
    x0, y0, x1, y1 = bounds
    ra, dec = wcs.pixel_to_world_values((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2)
    return float(ra), float(dec)


def exact_vis_tile(path: Path, *, ra: float, dec: float) -> SkyImage | None:
    """Crop an archive VIS cutout onto the exact 255-pixel NEXUS tile grid.

    The Euclid cutout service rounds a radius request to whole pixels, so a
    255-pixel request comes back 256-257 pixels on a side. Keep the native
    VIS pixels and rewrite the file as the 255×255 grid centered on the tile;
    ``None`` when the cutout cannot contain that grid.
    """
    side = nexus.NEXUS_TILE_SIDE
    image = SkyImage.read(path)
    if image.data.shape == (side, side):
        return image
    try:
        tile = registration.centered_grid(
            image, ra=ra, dec=dec, side=side, source_name=path.name,
            history="Euclid VIS archive cutout cropped to the exact NEXUS tile grid")
    except registration.GridOutsideImageError:
        return None
    with atomic.temporary_sibling(path, ".fits") as temporary:
        tile.write(temporary)
        os.replace(temporary, path)
    return tile


def has_bands(directory: Path, tile: Mapping[str, Any], bands: Iterable[str]) -> bool:
    files = nexus.euclid_files(tile)
    return all(downloaded_fits.is_readable_fits(directory / files.get(band, "")) for band in bands)


def has_registered_lr(directory: Path, tile: Mapping[str, Any]) -> bool:
    path = tile.get("lr_file")
    return isinstance(path, str) and downloaded_fits.is_readable_fits(directory / path)


def cache_tile_lr(directory: Path, tile: dict[str, Any]) -> tuple[np.ndarray, fits.Header]:
    """Register one cached NEXUS tile's four Euclid bands onto its VIS WCS."""
    source_index = int(tile.get("source_index", tile.get("index", 0)))
    lr_relative = str(tile.get("lr_file") or f"tiles/euclid_lr_vis_y_j_h_{source_index:04d}.fits")
    saved = read_band_cube(directory / lr_relative)
    if saved is not None:
        tile["lr_file"] = lr_relative
        return saved
    if not has_bands(directory, tile, Config.LR_INPUT_BAND_NAMES):
        raise RuntimeError("all four Euclid bands have not been cached for this tile")
    files = nexus.euclid_files(tile)
    vis = SkyImage.read(directory / files["VIS"])
    planes: list[np.ndarray] = []
    for band_name in Config.LR_INPUT_BAND_NAMES:
        image = SkyImage.read(directory / files[band_name])
        registered = image.data if band_name == "VIS" else registration.align_to_target(
            image.data, image.wcs, vis.wcs, (vis.data.shape[0], vis.data.shape[1]))
        if registered.shape != vis.data.shape or not fits_images.has_signal(registered):
            raise RuntimeError(f"{band_name} cannot be registered onto the VIS tile")
        if not np.all(np.isfinite(registered)):
            raise RuntimeError(f"{band_name} does not fully cover the VIS tile")
        planes.append(in_electrons(registered, image.header, band_name))
    cube = np.stack(planes, axis=-1).astype(np.float32)
    header = fits_images.primary_image_header(vis.header, vis.wcs, Path(files["VIS"]).name,
                                              "NEXUS Euclid VIS+Y+J+H registered input tile")
    header["BANDS"] = (",".join(Config.LR_INPUT_BAND_NAMES), "input channel order")
    header["REGWCS"] = ("VIS", "all Euclid input bands registered to VIS WCS")
    fits.PrimaryHDU(np.moveaxis(cube, -1, 0), header=header).writeto(
        directory / lr_relative, overwrite=True, output_verify="silentfix",
    )
    tile["lr_file"] = lr_relative
    tile["lr_metadata"] = fits_images.pixel_metadata(cube[..., 0], vis.wcs, header)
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
