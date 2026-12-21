"""The public NEXUS mosaics: one download each, and the cutouts and tiles read from them.

The archive gives whole mosaics (F200W is about 1 GB) and no cutout service, so a mosaic is kept and cropped
here.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
from astropy.coordinates import SkyCoord

from euclid_polish.config import Config
from euclid_polish_lab.catalog import downloaded_fits
from euclid_polish_lab.catalog.jwst_overlap import overlap_root
from euclid_polish_lab.eval.jwst_fields import locations, registration
from euclid_polish_lab.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish_lab.eval.real_tiles import fits_images, nexus
from euclid_polish_lab.io import atomic, fits_plane
from euclid_polish_lab.io.archive_values import safe_name

#: ``(x0, y0, x1, y1)`` of a tile in the pixels of its mosaic.
TileBounds = tuple[int, int, int, int]

# NEXUS's quick-release mosaics are deliberately cached once, then cropped
# locally.  The public archive distributes full mosaics (F200W is about 1 GB),
# not a cutout service, so this avoids a second multi-gigabyte transfer when a
# user compares another Euclid position from the same epoch/filter.
RELEASE_URL = "https://ariel.astro.illinois.edu/nexus/qdr/nircam"
PRODUCTS = {
    "F200W": {
        "filename": "nexus_central_deep_ep05_f200w_i2d_data.fits.gz",
        "pixel_scale_mas": 30,
        "download_size": "1.0 GB",
    },
    "F444W": {
        "filename": "nexus_central_deep_ep05_f444w_60mas_i2d_data.fits.gz",
        "pixel_scale_mas": 60,
        "download_size": "252 MB",
    },
}


def nexus_mosaic_root() -> Path:
    """Local cache for the large, public NEXUS QDR mosaics."""
    return overlap_root() / "nexus_mosaics"


def nexus_field_id(filter_name: str) -> str:
    """One field cache per released NEXUS epoch/filter mosaic."""
    return f"nexus-qdr-ep05-{safe_name(filter_name).lower()}-euclid255"


def nexus_pair_id(ra: float, dec: float, filter_name: str, size_arcsec: float) -> str:
    """Stable id for one NEXUS QDR / Euclid cutout pair."""
    filter_token = safe_name(filter_name).upper()
    return f"nexus-qdr-ep05-{filter_token}-{locations.location_id(ra, dec, size_arcsec)}"


def nexus_product_options() -> list[dict[str, Any]]:
    """Public QDR science mosaics supported by the NEXUS importer."""
    return [
        {"filter": filter_name, **details}
        for filter_name, details in PRODUCTS.items()
    ]


def _stream_to(url: str, target: Path, report: Callable[[int], None]) -> None:
    """Write the answer of ``url`` to ``target``; ``report`` hears the percentage when the server tells the
    size."""
    downloaded = 0
    with urlopen(url, timeout=60) as response, target.open("wb") as output:
        length = int(response.headers.get("Content-Length") or 0)
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            downloaded += len(chunk)
            if length:
                report(min(99, int(100 * downloaded / length)))


def download_mosaic(filter_name: str, *, progress: Progress | None = None) -> Path:
    """Fetch one published NEXUS QDR mosaic once, with an atomic cache write."""
    tick = progress or no_progress
    product = PRODUCTS.get(filter_name.upper())
    if product is None:
        raise ValueError(f"unsupported NEXUS quick-release filter {filter_name!r}")
    destination = nexus_mosaic_root() / str(product["filename"])
    if downloaded_fits.is_readable_fits(destination):
        tick(1, 4, f"reusing NEXUS {filter_name} mosaic")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    label = f"downloading NEXUS {filter_name} mosaic"
    tick(0, 4, f"{label} ({product['download_size']})")
    try:
        with atomic.temporary_sibling(destination, ".part") as temporary:
            _stream_to(f"{RELEASE_URL}/{product['filename']}", temporary,
                       lambda percent: tick(0, 4, f"{label} ({percent}%)"))
            if not downloaded_fits.is_readable_fits(temporary):
                raise RuntimeError("NEXUS quick-release response was not a readable FITS mosaic")
            os.replace(temporary, destination)
    except OSError as exc:
        raise RuntimeError(f"could not download NEXUS {filter_name} mosaic: {exc}") from exc
    return destination


def write_cutout(
    mosaic_path: Path,
    *,
    ra: float,
    dec: float,
    size_arcsec: float,
    destination: Path,
) -> SkyImage:
    """Extract a native-grid NEXUS cutout and preserve its science WCS.

    The mosaic (F200W: a 4.46 GB float32 plane, gzip-compressed) is never
    loaded whole: :mod:`fits_plane` streams only the rows the cutout spans,
    so a crop costs tens of MB instead of ~9 GB (the plane plus its
    ``astype`` copy)."""
    coordinate = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    with fits_plane.open_plane(mosaic_path) as plane:
        source_header = plane.header
        data, wcs = registration.native_sky_cutout(plane, plane.wcs, coordinate, size_arcsec)
    if not fits_images.has_signal(data):
        raise RuntimeError("selected NEXUS position has no usable mosaic pixels")
    header = fits_images.primary_image_header(source_header, wcs, mosaic_path.name, "Native NEXUS QDR cutout")
    cutout = SkyImage(data, header, wcs)
    cutout.write(destination)
    return cutout


def jwst_tile_side(filter_name: str) -> int:
    """Side in mosaic pixels of a tile of :data:`.nexus.NEXUS_TILE_SIDE` Euclid VIS pixels."""
    pixel_scale_arcsec = float(PRODUCTS[filter_name]["pixel_scale_mas"]) / 1000.0
    return int(round(nexus.NEXUS_TILE_SIDE * Config.VIS_PIXEL_SCALE_ARCSEC / pixel_scale_arcsec))


def source_tiles(plane: fits_plane.FitsPlane, *, filter_name: str) -> list[TileBounds]:
    """The bounds of every complete 255-Euclid-pixel tile of the mosaic that holds light, in mosaic order.

    The scan reads one full-width row strip at a time, so the whole plane is never in memory. Empty padded
    regions are left out here, before any request to the Euclid archive."""
    side = jwst_tile_side(filter_name)
    if side < 1:
        raise RuntimeError("NEXUS pixel scale cannot form Euclid-sized tiles")
    tiles = [(x0, y0, x0 + side, y0 + side)
             for y0 in range(0, plane.shape[0] - side + 1, side)
             for x0 in range(0, plane.shape[1] - side + 1, side)
             if fits_images.has_signal(plane[y0:y0 + side, x0:x0 + side])]
    if not tiles:
        raise RuntimeError("NEXUS mosaic has no non-empty 255-pixel Euclid tiles")
    return tiles


def write_source_tile(plane: fits_plane.FitsPlane, bounds: TileBounds, destination: Path) -> SkyImage:
    """Save one tile of the mosaic with its own pixels."""
    x0, y0, x1, y1 = bounds
    wcs = plane.wcs.slice((slice(y0, y1), slice(x0, x1)))
    header = fits_images.primary_image_header(plane.header, wcs, plane.path.name, "NEXUS native mosaic tile")
    tile = SkyImage(np.ascontiguousarray(plane[y0:y1, x0:x1], dtype=np.float32), header, wcs)
    tile.write(destination)
    return tile
