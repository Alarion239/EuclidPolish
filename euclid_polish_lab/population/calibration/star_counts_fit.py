"""Straight count law of the stars, with the Gaia counts next to it."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.tolerant import finite
from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish_lab.population.calibration.star_sample import StarRows
from euclid_polish_lab.population.survey.straight_region import StraightRegionFit, fit_straight_region

# Gaia (E)DR3 G-band AB and Vega zero points are 25.8010446445 and
# 25.6873668671 mag, respectively.  The archive's phot_g_mean_mag is Vega.
GAIA_G_AB_MINUS_VEGA_MAG = 25.8010446445 - 25.6873668671
# The fixed Gaia fields contain only a few thousand sources.  Searching
# for a 2.5-mag straight region in 0.1-mag cells would make Poisson
# structure decide the comparison, so Gaia is fitted at a stable 0.5-mag
# resolution; the Q1 law keeps its native 0.1-mag bins.
_GAIA_BIN_WIDTH_MAG = 0.5


@dataclass(frozen=True)
class GaiaCounts:
    """Differential Gaia G_AB counts [1 / arcmin² / mag] over the fixed Q1 fields."""

    magnitude: np.ndarray
    density: np.ndarray
    sigma: np.ndarray

    @classmethod
    def of(cls, gaia: StarRows, *, bright: float, faint: float) -> GaiaCounts:
        """Count the stars between two magnitudes, without the stars that the fields are centered on."""
        g_ab = np.asarray([
            value + GAIA_G_AB_MINUS_VEGA_MAG
            for row in gaia.rows
            if str(row.get("central_selected_star") or "0").strip() != "1"
            and (value := finite(row.get("g_mag"))) is not None
        ], dtype=np.float64)
        edges = fixed_width_edges(bright, faint, _GAIA_BIN_WIDTH_MAG)
        counts, _ = np.histogram(g_ab, bins=edges)
        exposure = gaia.area_arcmin2 * np.diff(edges)
        return cls(0.5 * (edges[:-1] + edges[1:]), counts / exposure, np.sqrt(counts) / exposure)

    def line(self, fit: Mapping[str, Any] | None) -> list[float] | None:
        """The fitted straight line at the bins; ``None`` when ``fit`` has none."""
        slope, intercept = (finite((fit or {}).get(name)) for name in ("slope", "intercept"))
        if slope is None or intercept is None:
            return None
        return np.power(10.0, slope * self.magnitude + intercept).tolist()


def fixed_width_edges(lower: float, upper: float, width: float) -> np.ndarray:
    """Histogram edges that stop at ``upper`` instead of adding an empty bin."""
    edges = np.arange(lower, upper + 0.5 * width, width, dtype=np.float64)
    if edges[-1] < upper - 1e-9:
        return np.append(edges, upper)
    edges[-1] = upper
    return edges


def fit_star_magnitude_law(
    gaia: GaiaCounts, q1_counts: Mapping[str, Any],
) -> tuple[StraightMagnitudeLaw, dict[str, Any]]:
    """Fit the count law of the stars to the Q1 counts, and Gaia's own line for comparison.

    Parameters
    ----------
    gaia : GaiaCounts
        Never enters the law: without a straight region in it only the comparison is missing.
    q1_counts : mapping
        The stored PHZ_STAR_PROB-weighted VIS counts.

    Returns
    -------
    law : StraightMagnitudeLaw
        The Q1 law over the magnitudes that are generated.
    diagnostics : dict
        The straight regions ``"q1"`` and ``"gaia"``; the latter may be ``None``.
    """
    edges = np.asarray(q1_counts["edges"], dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    region = _q1_region(centers, np.diff(edges), q1_counts)
    covariance = region.covariance
    law = StraightMagnitudeLaw(
        slope=region.slope,
        intercept=region.intercept,
        mag_bright=float(Config.STAR_MAG_BRIGHT),
        mag_faint=float(Config.STAR_MAG_FAINT),
        fit_bright=float(centers[region.start]),
        fit_faint=float(centers[region.stop - 1]),
        covariance=(
            (float(covariance[0, 0]), float(covariance[0, 1])),
            (float(covariance[1, 0]), float(covariance[1, 1])),
        ),
        r_squared=region.r_squared,
        rms_log10_density=region.rms,
        source=(
            "straight region of the Euclid Q1 PHZ_STAR_PROB-weighted VIS "
            "counts; Gaia G_AB counts are a comparison only"
        ),
    )
    return law, {
        "q1": {
            "band": "Euclid VIS",
            "bin_width_mag": float(np.median(np.diff(edges))),
            **_region_payload(region, centers),
        },
        "gaia": _gaia_comparison(gaia, region),
    }


def _q1_region(centers: np.ndarray, widths: np.ndarray, q1_counts: Mapping[str, Any]) -> StraightRegionFit:
    area = float(q1_counts["footprint_area_arcmin2"])
    expected = np.asarray([float(item["expected_stars"]) for item in q1_counts["bins"]], dtype=np.float64)
    sigma = np.asarray([
        math.sqrt(
            max(float(item["classified_rows"]), 0.0)
            + max(float(item["classification_variance"]), 0.0)
        ) / area / float(width)
        for item, width in zip(q1_counts["bins"], widths, strict=True)
    ], dtype=np.float64)
    try:
        return fit_straight_region(
            centers, expected / (area * widths), sigma, minimum_span_mag=2.5, minimum_r_squared=0.99)
    except ValueError as exc:
        raise ValueError(
            "Q1 PHZ_STAR_PROB VIS counts have no 2.5-mag straight region "
            "at 0.1-mag resolution with R² >= 0.99"
        ) from exc


def _gaia_comparison(gaia: GaiaCounts, q1_region: StraightRegionFit) -> dict[str, Any] | None:
    """Gaia's own straight region and how far its slope is from the Q1 slope."""
    try:
        region = fit_straight_region(
            gaia.magnitude, gaia.density, gaia.sigma, minimum_span_mag=2.5, minimum_r_squared=0.99)
    except ValueError:
        return None
    slope_sigma = math.sqrt(
        max(float(region.covariance[0, 0]), 0.0) + max(float(q1_region.covariance[0, 0]), 0.0))
    return {
        "band": "Gaia G_AB",
        "role": "comparison only",
        "bin_width_mag": _GAIA_BIN_WIDTH_MAG,
        **_region_payload(region, gaia.magnitude),
        "slope_difference_sigma": (
            (region.slope - q1_region.slope) / slope_sigma if slope_sigma > 0.0 else None),
    }


def _region_payload(region: StraightRegionFit, centers: np.ndarray) -> dict[str, float]:
    return {
        "fit_bright": float(centers[region.start]),
        "fit_faint": float(centers[region.stop - 1]),
        "slope": float(region.slope),
        "intercept": float(region.intercept),
        "r_squared": float(region.r_squared),
        "rms_log10_density": float(region.rms),
    }
