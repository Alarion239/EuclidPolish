"""The public NEXUS mosaics: one download each, and the cutouts and tiles read from them.

The archive gives whole mosaics (F200W is about 1 GB) and no cutout service, so a mosaic is kept and cropped
here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from euclid_polish.catalog import downloaded_fits
from euclid_polish.catalog.jwst_overlap import overlap_root
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import locations, registration
from euclid_polish.eval.real_tiles import fits_images, nexus
from euclid_polish.io import atomic, fits_plane
from euclid_polish.io.archive_values import safe_name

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


def download_mosaic(
    filter_name: str, *, progress: Any | None = None,
) -> Path:
    """Fetch one published NEXUS QDR mosaic once, with an atomic cache write."""
    product = PRODUCTS.get(filter_name.upper())
    if product is None:
        raise ValueError(f"unsupported NEXUS quick-release filter {filter_name!r}")
    destination = nexus_mosaic_root() / str(product["filename"])
    if downloaded_fits.is_readable_fits(destination):
        if progress:
            progress(1, 4, f"reusing NEXUS {filter_name} mosaic")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASE_URL}/{product['filename']}"
    downloaded = 0
    if progress:
        progress(0, 4, f"downloading NEXUS {filter_name} mosaic ({product['download_size']})")
    try:
        with atomic.temporary_sibling(destination, ".part") as temporary:
            with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
                length = int(response.headers.get("Content-Length") or 0)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if progress and length:
                        percent = min(99, int(100 * downloaded / length))
                        progress(0, 4, f"downloading NEXUS {filter_name} mosaic ({percent}%)")
            if not downloaded_fits.is_readable_fits(temporary):
                raise RuntimeError("NEXUS quick-release response was not a readable FITS mosaic")
            os.replace(temporary, destination)
    except OSError as exc:
        raise RuntimeError(f"could not download NEXUS {filter_name} mosaic: {exc}") from exc
    return destination


def close_plane(data: Any) -> None:
    """Close a :class:`fits_plane.FitsPlane` (a plain array needs nothing)."""
    if isinstance(data, fits_plane.FitsPlane):
        data.close()


def write_cutout(
    mosaic_path: Path,
    *,
    ra: float,
    dec: float,
    size_arcsec: float,
    destination: Path,
) -> tuple[np.ndarray, Any, Any]:
    """Extract a native-grid NEXUS cutout and preserve its science WCS.

    The mosaic (F200W: a 4.46 GB float32 plane, gzip-compressed) is never
    loaded whole: :mod:`fits_plane` streams only the rows the cutout spans,
    so a crop costs tens of MB instead of ~9 GB (the plane plus its
    ``astype`` copy)."""
    coordinate = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    with fits_plane.open_plane(mosaic_path) as plane:
        header = plane.header
        cutout, cutout_wcs = registration.native_sky_cutout(plane, plane.wcs, coordinate, size_arcsec)
    if not fits_images.has_signal(cutout):
        raise RuntimeError("selected NEXUS position has no usable mosaic pixels")
    cutout_header = fits_images.primary_image_header(
        header, cutout_wcs, mosaic_path.name, "Native NEXUS QDR cutout",
    )
    fits.PrimaryHDU(cutout, header=cutout_header).writeto(
        destination, overwrite=True, output_verify="silentfix",
    )
    return cutout, cutout_header, cutout_wcs


def source_tiles(
    mosaic_path: Path, *, filter_name: str,
) -> tuple[fits_plane.FitsPlane, Any, Any, list[tuple[int, int, int, int]]]:
    """Derive complete 255-Euclid-pixel tiles from the mosaic WCS itself.

    Returns the mosaic as an OPEN :class:`fits_plane.FitsPlane` (sliced like
    an array; the caller closes it): the scan reads one full-width row strip
    at a time, so the whole plane is never in memory."""
    product = PRODUCTS[filter_name]
    jwst_side = int(round(
        nexus.NEXUS_TILE_SIDE * Config.VIS_PIXEL_SCALE_ARCSEC
        / (float(product["pixel_scale_mas"]) / 1000.0)
    ))
    if jwst_side < 1:
        raise RuntimeError("NEXUS pixel scale cannot form Euclid-sized tiles")
    plane = fits_plane.open_plane(mosaic_path)
    try:
        tiles: list[tuple[int, int, int, int]] = []
        for y0 in range(0, plane.shape[0] - jwst_side + 1, jwst_side):
            for x0 in range(0, plane.shape[1] - jwst_side + 1, jwst_side):
                tile = plane[y0:y0 + jwst_side, x0:x0 + jwst_side]
                # Keep the source mosaic's natural footprint and omit empty
                # padded regions before issuing any Euclid archive requests.
                if fits_images.has_signal(tile):
                    tiles.append((x0, y0, x0 + jwst_side, y0 + jwst_side))
        if not tiles:
            raise RuntimeError("NEXUS mosaic has no non-empty 255-pixel Euclid tiles")
    except BaseException:
        plane.close()
        raise
    return plane, plane.header, plane.wcs, tiles


def write_source_tile(
    data: np.ndarray, header: Any, wcs: Any,
    bounds: tuple[int, int, int, int], destination: Path,
    *, product_name: str,
) -> tuple[np.ndarray, Any, Any, float, float]:
    """Save one exact source-pixel NEXUS tile and return its sky centre."""
    x0, y0, x1, y1 = bounds
    tile = np.ascontiguousarray(data[y0:y1, x0:x1], dtype=np.float32)
    tile_wcs = wcs.slice((slice(y0, y1), slice(x0, x1)))
    centre = tile_wcs.pixel_to_world((tile.shape[1] - 1) / 2, (tile.shape[0] - 1) / 2)
    tile_header = fits_images.primary_image_header(header, tile_wcs, product_name, "NEXUS native mosaic tile")
    fits.PrimaryHDU(tile, header=tile_header).writeto(
        destination, overwrite=True, output_verify="silentfix",
    )
    return tile, tile_header, tile_wcs, float(centre.ra.deg), float(centre.dec.deg)
