"""Half-light radii of the galaxies in a clean synthetic image."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import finite

#: Radii beyond this many HR pixels are not followed.
_MAX_APERTURE_PIXELS = 120.0
_MAX_CONTAMINATION = 0.10


@dataclass(frozen=True)
class _FieldGalaxies:
    """The galaxies of one field as the catalog describes them; positions are in whole pixels."""

    row: np.ndarray
    x: np.ndarray
    y: np.ndarray
    flux: np.ndarray
    radius_arcsec: np.ndarray

    @classmethod
    def from_catalog(cls, rows: list[dict[str, Any]], pixel_scale_arcsec: float) -> _FieldGalaxies:
        galaxies = []
        for index, row in enumerate(rows):
            if str(row.get("type", "")).lower() not in {"galaxy", "lens"}:
                continue
            x, y, flux = (finite(row.get(column)) for column in ("x_pix", "y_pix", "flux_vis_e"))
            if x is None or y is None or flux is None or flux <= 0.0:
                continue
            radius = finite(row.get("re_arcsec")) or pixel_scale_arcsec
            galaxies.append((index, round(x), round(y), flux, radius))
        row_index, x, y, flux, radius = np.asarray(galaxies, dtype=np.float64).reshape(-1, 5).T
        return cls(row_index.astype(int), x.astype(int), y.astype(int), flux, radius)


def measure_half_light_radii(
    vis_image: np.ndarray, rows: list[dict[str, Any]], *, pixel_scale_arcsec: float,
) -> dict[int, float]:
    """Measure rendered circular half-light radii in one clean VIS scene.

    The clean record is starless and noiseless but contains every galaxy in
    the field. The total flux of the catalog gives the end of the curve of
    growth, which the image alone does not define. Galaxies whose half-light
    aperture could contain more than ten per cent catalog flux from neighbors
    are left out, so the result covers isolated galaxies and is not a
    deblended measurement.

    Parameters
    ----------
    vis_image : array
        The clean VIS image.
    rows : list of dict
        The catalog rows of the field.
    pixel_scale_arcsec : float
        Pixel scale of the image.

    Returns
    -------
    dict
        Radius in arcsec by the index of the row.
    """
    image = np.asarray(vis_image, dtype=np.float64)
    if image.ndim != 2 or pixel_scale_arcsec <= 0.0:
        return {}
    galaxies = _FieldGalaxies.from_catalog(rows, pixel_scale_arcsec)
    measured = {}
    for index, row in enumerate(galaxies.row.tolist()):
        radius = _half_light_radius(image, galaxies, index, pixel_scale_arcsec)
        if radius is not None and _is_isolated(galaxies, index, radius, pixel_scale_arcsec):
            measured[row] = max(radius, pixel_scale_arcsec)
    return measured


def _half_light_radius(
    image: np.ndarray, galaxies: _FieldGalaxies, index: int, pixel_scale_arcsec: float,
) -> float | None:
    """Radius in arcsec that holds half of the catalog flux, ``None`` when the image is too small for it."""
    height, width = image.shape
    x, y = int(galaxies.x[index]), int(galaxies.y[index])
    reach = min(
        min(x, y, width - 1 - x, height - 1 - y),
        max(12.0, 8.0 * float(galaxies.radius_arcsec[index]) / pixel_scale_arcsec),
        _MAX_APERTURE_PIXELS,
    )
    if reach < 2.0:
        return None
    x_low, y_low = max(0, math.floor(x - reach)), max(0, math.floor(y - reach))
    cutout = image[y_low:min(height, math.ceil(y + reach) + 1), x_low:min(width, math.ceil(x + reach) + 1)]
    yy, xx = np.indices(cutout.shape, dtype=np.float64)
    distance = np.hypot(xx + x_low - x, yy + y_low - y)
    inside = distance <= reach
    order = np.argsort(distance[inside])
    growth = np.cumsum(np.maximum(cutout[inside], 0.0)[order])
    crossing = int(np.searchsorted(growth, 0.5 * galaxies.flux[index]))
    if crossing >= growth.size:
        return None
    return float(distance[inside][order[crossing]] * pixel_scale_arcsec)


def _is_isolated(
    galaxies: _FieldGalaxies, index: int, radius_arcsec: float, pixel_scale_arcsec: float,
) -> bool:
    """Whether the neighbors that can reach into the aperture are faint against the galaxy.

    Four nominal radii are a cautious limit of a galaxy's light. Comparing fluxes keeps a bright, large
    galaxy although many much fainter ones share its field.
    """
    distance = pixel_scale_arcsec * np.hypot(
        galaxies.x - galaxies.x[index], galaxies.y - galaxies.y[index])
    reaches = distance - 4.0 * np.maximum(galaxies.radius_arcsec, pixel_scale_arcsec) <= radius_arcsec
    reaches[index] = False
    contamination = float(np.sum(galaxies.flux[reaches])) / float(galaxies.flux[index])
    return contamination <= _MAX_CONTAMINATION
