"""Cutouts on the pixel grid of their image and sampling of an image on the grid of another."""

from __future__ import annotations

from typing import Any

import astropy.units as u
import numpy as np
from astropy.nddata import Cutout2D
from scipy.ndimage import map_coordinates

#: A pair's Euclid VIS box counts as covered when this fraction of its pixels
#: is observed (finite and non-zero: MER mosaics zero-fill unobserved sky).
FULL_COVERAGE_FRACTION = 0.995


def coverage_fraction(data: np.ndarray) -> float:
    """Fraction of a cutout's pixels that are observed (finite, non-zero)."""
    array = np.asarray(data)
    if array.size == 0:
        return 0.0
    return float(np.mean(np.isfinite(array) & (array != 0)))


def native_sky_cutout(
    data: np.ndarray, wcs: Any, coordinate: Any, size_arcsec: float,
) -> tuple[np.ndarray, Any]:
    """Crop a field on its source WCS without changing its pixel scale."""
    cutout = Cutout2D(
        data,
        position=coordinate,
        size=float(size_arcsec) * u.arcsec,
        wcs=wcs,
        mode="partial",
        fill_value=np.nan,
    )
    return np.asarray(cutout.data, np.float32), cutout.wcs


def align_to_target(data: np.ndarray, source_wcs: Any, target_wcs: Any, shape: tuple[int, int]) -> np.ndarray:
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
