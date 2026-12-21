"""Cutouts on the pixel grid of their image and sampling of an image on the grid of another."""

from __future__ import annotations

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
from astropy.nddata.utils import NoOverlapError, PartialOverlapError
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

from euclid_polish_lab.eval.jwst_fields.sky_image import SkyImage
from euclid_polish_lab.eval.real_tiles import fits_images
from euclid_polish_lab.io.fits_plane import FitsPlane

#: A pair's Euclid VIS box counts as covered when this fraction of its pixels
#: is observed (finite and non-zero: MER mosaics zero-fill unobserved sky).
FULL_COVERAGE_FRACTION = 0.995


class GridOutsideImageError(ValueError):
    """An image does not hold every pixel of the grid that was asked for."""


def coverage_fraction(data: np.ndarray) -> float:
    """Fraction of a cutout's pixels that are observed (finite, non-zero)."""
    array = np.asarray(data)
    if array.size == 0:
        return 0.0
    return float(np.mean(np.isfinite(array) & (array != 0)))


def native_sky_cutout(
    data: np.ndarray | FitsPlane, wcs: WCS, coordinate: SkyCoord, size_arcsec: float,
) -> tuple[np.ndarray, WCS]:
    """Crop a field on its source WCS without changing its pixel scale."""
    cutout = Cutout2D(
        data,
        position=coordinate,
        size=float(size_arcsec) * u.arcsec,
        wcs=wcs,
        mode="partial",
        fill_value=np.nan,
    )
    if cutout.wcs is None:
        raise ValueError("a sky cutout needs the WCS of its image")
    return np.asarray(cutout.data, np.float32), cutout.wcs


def centered_grid(image: SkyImage, *, ra: float, dec: float, side: int,
                  source_name: str, history: str) -> SkyImage:
    """``image`` cropped to exactly ``side`` × ``side`` of its own pixels around a position;
    :class:`GridOutsideImageError` when it does not hold all of them."""
    try:
        cutout = Cutout2D(image.data, position=SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs"),
                          size=(side, side), wcs=image.wcs, mode="strict")
    except (NoOverlapError, PartialOverlapError, ValueError) as exc:
        raise GridOutsideImageError(str(exc)) from exc
    if cutout.wcs is None:
        raise ValueError(f"{source_name} has no sky coordinates")
    header = fits_images.primary_image_header(image.header, cutout.wcs, source_name, history)
    return SkyImage(np.ascontiguousarray(cutout.data, dtype=np.float32), header, cutout.wcs)


def align_to_target(data: np.ndarray, source_wcs: WCS, target_wcs: WCS, shape: tuple[int, int]) -> np.ndarray:
    """Sample a source image on the target WCS grid using bilinear pixels."""
    yy, xx = np.indices(shape, dtype=np.float64)
    sky = target_wcs.pixel_to_world(xx, yy)
    source_x, source_y = source_wcs.world_to_pixel(sky)
    coordinates = np.asarray([source_y, source_x])
    valid = map_coordinates(
        np.isfinite(data).astype(np.float32), coordinates, order=0, mode="constant", cval=0.0,
    ) > 0.5
    sampled = map_coordinates(
        np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0),
        coordinates, order=1, mode="constant", cval=0.0,
    ).astype(np.float32)
    sampled[~valid] = np.nan
    return sampled
