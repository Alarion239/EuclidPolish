"""Densities of galaxies per unit of magnitude, size and color, in the bins all sources share."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from euclid_polish.config import Config

MAG_EDGES = np.arange(14.0, 30.0001, 0.25)
RADIUS_MAX_VIS_PIXELS = 100.0
RADIUS_MAX_ARCSEC = RADIUS_MAX_VIS_PIXELS * float(Config.VIS_PIXEL_SCALE_ARCSEC)
LOG_RADIUS_EDGES = np.arange(-2.4, np.log10(RADIUS_MAX_ARCSEC) + 0.0001, 0.10)
COLOR_EDGES = np.arange(-2.0, 4.0001, 0.1)


@dataclass(frozen=True)
class ColorPanel:
    """One color: the fluxes of the census whose ratio it is, and its column in the synthetic catalogs."""

    key: str
    label: str
    numerator: str
    denominator: str
    synthetic_column: str


COLOR_PANELS: tuple[ColorPanel, ...] = (
    ColorPanel("color_vis_y", "VIS − Y colour",
               "flux_y_2fwhm_aper_uJy", "flux_vis_2fwhm_aper_uJy", "vis_minus_y_mag"),
    ColorPanel("color_y_j", "Y − J colour",
               "flux_j_2fwhm_aper_uJy", "flux_y_2fwhm_aper_uJy", "y_j_color_mag"),
    ColorPanel("color_j_h", "J − H colour",
               "flux_h_2fwhm_aper_uJy", "flux_j_2fwhm_aper_uJy", "j_h_color_mag"),
)


@dataclass(frozen=True)
class SourceCurves:
    """What one source of galaxies adds to the page.

    ``summary`` describes the source. ``densities`` holds its main curve per parameter (``magnitude``,
    ``radius`` or a color key); ``brightness`` and ``radii`` hold one curve per estimator.
    ``missing_brightness`` and ``missing_radii`` tell the reader which estimators could not be read.
    """

    summary: dict[str, Any]
    densities: dict[str, dict[str, Any]] = field(default_factory=dict)
    brightness: dict[str, dict[str, Any]] = field(default_factory=dict)
    radii: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_brightness: list[str] = field(default_factory=list)
    missing_radii: list[str] = field(default_factory=list)

    @classmethod
    def unavailable(cls, detail: str, *, missing_radii: list[str] | None = None) -> SourceCurves:
        """The source cannot be shown; ``detail`` tells what to do about it."""
        return cls({"available": False, "detail": detail}, missing_radii=missing_radii or [])


def density_curve(edges: np.ndarray, counts: np.ndarray, area: float, definition: str) -> dict[str, Any]:
    """Counts in bins as a density per unit of the bins and per square arcminute."""
    width = np.diff(edges)
    density = np.divide(
        np.asarray(counts, dtype=np.float64), area * width, out=np.zeros_like(width), where=width > 0)
    return {
        "x": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "density": density.tolist(),
        "weighted_count": float(np.sum(counts)),
        "definition": definition,
    }


def normalized_density(density: np.ndarray, bin_width: np.ndarray) -> np.ndarray:
    """Scale a density to an integral of one.

    Raises
    ------
    ValueError
        When the density is negative, not finite or zero everywhere, or does not fit the bins.
    """
    values = np.asarray(density, dtype=np.float64)
    width = np.asarray(bin_width, dtype=np.float64)
    if (
        values.ndim != 1
        or values.shape != width.shape
        or not np.all(np.isfinite(values) & (values >= 0.0))
        or not np.all(np.isfinite(width) & (width > 0.0))
    ):
        raise ValueError("radius density cannot be normalized")
    total = float(np.sum(values * width))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("radius density cannot be normalized")
    return values / total


def brightness_curve(
    values: np.ndarray,
    area: float,
    *,
    label: str,
    survey: str,
    band: str,
    estimator: str,
    selection: str,
    weights: np.ndarray | None = None,
    default_on: bool = False,
) -> dict[str, Any]:
    """Number counts of one kind of AB magnitude."""
    magnitudes = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(magnitudes) & (magnitudes >= MAG_EDGES[0]) & (magnitudes < MAG_EDGES[-1])
    used_weights = None if weights is None else np.asarray(weights, dtype=np.float64)[valid]
    counts, _ = np.histogram(magnitudes[valid], MAG_EDGES, weights=used_weights)
    return {
        **density_curve(MAG_EDGES, counts, area, estimator),
        "label": label,
        "survey": survey,
        "band": band,
        "estimator": estimator,
        "selection": selection,
        "default_on": default_on,
    }


def radius_curve(
    values_arcsec: np.ndarray,
    area: float,
    *,
    label: str,
    source: str,
    radius_type: str,
    definition: str,
    weights: np.ndarray | None = None,
    default_on: bool = False,
) -> dict[str, Any]:
    """Number counts of one kind of radius, per decade."""
    values = np.asarray(values_arcsec, dtype=np.float64)
    valid = np.isfinite(values) & (values > 0.0)
    used_weights = None if weights is None else np.asarray(weights, dtype=np.float64)[valid]
    counts, _ = np.histogram(np.log10(values[valid]), LOG_RADIUS_EDGES, weights=used_weights)
    return {
        **density_curve(LOG_RADIUS_EDGES, counts, area, definition),
        "label": label,
        "source": source,
        "radius_type": radius_type,
        "units": "arcsec",
        "normalization": "surface_density",
        "default_on": default_on,
    }
