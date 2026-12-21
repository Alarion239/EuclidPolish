"""Cutting the same tile out of the images of the four bands without resampling them."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.fits.verify import VerifyError
from astropy.wcs import WCS

from euclid_polish.io.fits_values import image_hdu, images, number
from euclid_polish_lab.eval.real_tiles.archive_fields import ARCHIVE_RATE_UNITS, normalized_unit
from euclid_polish_lab.eval.real_tiles.archive_manifest import BAND_NAMES, TILE_SIZE
from euclid_polish_lab.eval.real_tiles.archive_plan import WCS_TOLERANCE_PIXELS

__all__ = ["BandImage", "GridOffsets", "aligned_crops", "read_band_image", "tile_sky"]


@dataclass(frozen=True)
class BandImage:
    """Pixels of one band as the archive sent them, with their header."""

    data: np.ndarray
    header: fits.Header


def read_band_image(path: Path, band_name: str) -> BandImage:
    """Read the image of one band from a cutout of the archive.

    The image named after the band is used, or the first one if none has that name. The file is not
    verified: a raw product of Q1 can have a number as the name of its image.

    Raises
    ------
    ValueError
        If the file cannot be read, or its image is too small, or lacks a zero point, a rate unit or a WCS.
    """
    try:
        with fits.open(path, memmap=False) as hdul:
            try:
                named = image_hdu(hdul, band_name)
                found = [] if named.data is None else [(np.asarray(named.data), named.header)]
            except KeyError:
                found = images(hdul)
            if not found:
                raise ValueError(f"{path} has no image data for {band_name}")
            data, header = np.array(found[0][0], copy=True), found[0][1].copy(strip=True)
    except (OSError, ValueError, VerifyError) as exc:
        raise ValueError(f"Cannot read {band_name} archive cutout {path}: {exc}") from exc
    if data.ndim != 2 or min(data.shape) < TILE_SIZE:
        raise ValueError(
            f"{band_name} archive cutout has unusable shape {data.shape}"
        )
    try:
        zeropoint = number(header, "MAGZERO")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{band_name} archive cutout has no finite MAGZERO") from exc
    if not math.isfinite(zeropoint):
        raise ValueError(f"{band_name} archive cutout has no finite MAGZERO")
    unit = normalized_unit(header)
    if unit not in ARCHIVE_RATE_UNITS:
        raise ValueError(f"{band_name} archive cutout has unsupported BUNIT {unit!r}")
    wcs = WCS(header).celestial
    if not wcs.has_celestial or wcs.pixel_n_dim != 2 or wcs.world_n_dim != 2:
        raise ValueError(f"{band_name} archive cutout has no two-axis celestial WCS")
    return BandImage(data, header)


def tile_sky(header: fits.Header, x0: int = 0, y0: int = 0) -> SkyCoord:
    """Sky positions of the control points of the tile whose first pixel is ``(x0, y0)``, counted from 0."""
    x, y = _control_points()
    sky = WCS(header).celestial.pixel_to_world(x + x0, y + y0)
    if not isinstance(sky, SkyCoord):
        raise ValueError("the header has no celestial WCS")
    return sky


def _control_points() -> tuple[np.ndarray, np.ndarray]:
    """``(x, y)`` of the corners, edge centers and center of a tile: two grids that agree there agree."""
    edge = float(TILE_SIZE - 1)
    places = np.asarray([0.0, edge / 2.0, edge])
    return np.tile(places, 3), np.repeat(places, 3)


@dataclass(frozen=True)
class GridOffsets:
    """Distance in pixels between the control points of a tile and the same sky in another image."""

    x: np.ndarray
    y: np.ndarray

    @classmethod
    def of(cls, header: fits.Header, sky: SkyCoord) -> GridOffsets:
        """The offsets of the positions ``sky`` of the control points in the image of ``header``."""
        control_x, control_y = _control_points()
        x, y = WCS(header).celestial.world_to_pixel(sky)
        return cls(np.asarray(x, dtype=np.float64) - control_x, np.asarray(y, dtype=np.float64) - control_y)

    @property
    def finite(self) -> bool:
        """Whether every control point lies on the projection of the image."""
        return bool(np.all(np.isfinite(self.x)) and np.all(np.isfinite(self.y)))

    def residual(self, x0: int = 0, y0: int = 0) -> float:
        """Largest deviation from a shift by ``(x0, y0)``."""
        return max(float(np.max(np.abs(self.x - x0))), float(np.max(np.abs(self.y - y0))))


def _centered_tile_sky(vis_header: fits.Header, ra: float, dec: float) -> SkyCoord:
    """Sky positions of the control points of the VIS tile whose center is nearest to a position."""
    wcs = WCS(vis_header).celestial
    x, y = np.asarray(
        wcs.world_to_pixel(SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame="icrs")), dtype=np.float64)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Requested field centre is outside the VIS WCS")
    center = (TILE_SIZE - 1) / 2.0
    return tile_sky(vis_header, math.floor(x - center + 0.5), math.floor(y - center + 0.5))


def _crop(image: BandImage, band_name: str, sky: SkyCoord) -> BandImage:
    """The tile of one band at the control points ``sky``, with a header that describes it."""
    offsets = GridOffsets.of(image.header, sky)
    if not offsets.finite:
        raise ValueError(f"{band_name} WCS cannot map the VIS output grid")
    x0, y0 = int(np.rint(np.median(offsets.x))), int(np.rint(np.median(offsets.y)))
    residual = offsets.residual(x0, y0)
    if residual > WCS_TOLERANCE_PIXELS:
        raise ValueError(
            f"{band_name} is not on the VIS pixel grid: maximum WCS "
            f"residual {residual:.6g}px"
        )
    height, width = image.data.shape
    if x0 < 0 or y0 < 0 or y0 + TILE_SIZE > height or x0 + TILE_SIZE > width:
        raise ValueError(
            f"{band_name} does not cover the requested {TILE_SIZE}px crop "
            f"at source origin ({x0}, {y0}) in shape {image.data.shape}"
        )
    tile = np.array(image.data[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE], copy=True)
    if not np.all(np.isfinite(tile)):
        raise ValueError(f"{band_name} crop contains non-finite pixels")
    header = _crop_header(image, band_name, x0, y0)
    residual = GridOffsets.of(header, sky).residual()
    if residual > WCS_TOLERANCE_PIXELS:
        raise ValueError(
            f"{band_name} crop header loses alignment by "
            f"{residual:.6g}px"
        )
    return BandImage(tile, header)


def _crop_header(image: BandImage, band_name: str, x0: int, y0: int) -> fits.Header:
    header = image.header.copy(strip=True)
    try:
        header["CRPIX1"] = number(image.header, "CRPIX1") - x0
        header["CRPIX2"] = number(image.header, "CRPIX2") - y0
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{band_name} cannot adjust its crop WCS") from exc
    height, width = image.data.shape
    header["EXTNAME"] = band_name
    if not normalized_unit(header):
        header["BUNIT"] = ("adu/s", "Archive mosaic rate units")
    header["SRCNX"] = (int(width), "Source cutout width")
    header["SRCNY"] = (int(height), "Source cutout height")
    header["CROPX0"] = (x0, "Zero-based source crop x origin")
    header["CROPY0"] = (y0, "Zero-based source crop y origin")
    return header


def aligned_crops(band_images: Mapping[str, BandImage], *, ra: float, dec: float) -> dict[str, BandImage]:
    """Cut the tile around a position out of every band.

    The mosaics of one tile share their pixel grid, so whole-pixel shifts suffice.

    Parameters
    ----------
    band_images : mapping
        The image of each band, VIS first.
    ra, dec : float
        Center of the tile in degrees.

    Raises
    ------
    ValueError
        If a band is missing, does not cover the tile, has pixels that are not finite, or lies on another
        grid than VIS.
    """
    if list(band_images) != list(BAND_NAMES):
        raise ValueError(f"Raw bands must be ordered as {list(BAND_NAMES)!r}")
    sky = _centered_tile_sky(band_images["VIS"].header, ra, dec)
    return {band_name: _crop(image, band_name, sky) for band_name, image in band_images.items()}
