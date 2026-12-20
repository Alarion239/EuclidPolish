"""Straight count law of the stars, with the Gaia counts next to it."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.tolerant import finite
from euclid_polish.population.calibration.star_sample import GAIA_G_AB_MINUS_VEGA_MAG
from euclid_polish.population.magnitude_law import StraightMagnitudeLaw, fit_straight_region

GAIA_BIN_WIDTH_MAG = 0.5


def fixed_width_edges(lower: float, upper: float, width: float) -> np.ndarray:
    """Histogram edges that stop at ``upper`` instead of adding an empty bin."""
    edges = np.arange(lower, upper + 0.5 * width, width, dtype=np.float64)
    if edges[-1] < upper - 1e-9:
        edges = np.append(edges, upper)
    else:
        edges[-1] = upper
    return edges


def fit_star_magnitude_law(
    gaia_rows: list[dict[str, str]],
    gaia_meta: dict[str, Any],
    q1_counts: dict[str, Any],
) -> tuple[StraightMagnitudeLaw, dict[str, Any]]:
    """Fit the Q1 PHZ VIS count law; fit Gaia G separately to compare."""
    edges = np.asarray(q1_counts["edges"], dtype=np.float64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    gaia_area = float(gaia_meta["area_arcmin2"])
    q1_area = float(q1_counts["footprint_area_arcmin2"])
    gaia_magnitudes = np.asarray([
        float(value) + GAIA_G_AB_MINUS_VEGA_MAG
        for row in gaia_rows
        if str(row.get("central_selected_star") or "0").strip() != "1"
        and (value := finite(row.get("g_mag"))) is not None
    ], dtype=np.float64)
    # The fixed Gaia fields contain only a few thousand sources.  Searching
    # for a 2.5-mag straight region in 0.1-mag cells would make Poisson
    # structure decide the comparison, so Gaia is fitted at a stable 0.5-mag
    # resolution; the Q1 law keeps its native 0.1-mag bins.
    gaia_edges = np.arange(
        float(Config.STAR_MAG_BRIGHT),
        float(Config.STAR_MAG_FAINT) + 0.5 * GAIA_BIN_WIDTH_MAG,
        GAIA_BIN_WIDTH_MAG,
        dtype=np.float64,
    )
    if not math.isclose(
        float(gaia_edges[-1]), float(Config.STAR_MAG_FAINT),
        rel_tol=0.0, abs_tol=1e-9,
    ):
        raise ValueError("Gaia fit limits must divide into 0.5-mag brackets")
    gaia_centres = 0.5 * (gaia_edges[:-1] + gaia_edges[1:])
    gaia_widths = np.diff(gaia_edges)
    gaia_counts, _ = np.histogram(gaia_magnitudes, bins=gaia_edges)
    gaia_density = gaia_counts / (gaia_area * gaia_widths)
    gaia_sigma = np.sqrt(gaia_counts) / (gaia_area * gaia_widths)

    q1_expected = np.asarray([
        float(item["expected_stars"]) for item in q1_counts["bins"]
    ], dtype=np.float64)
    q1_density = q1_expected / (q1_area * widths)
    q1_sigma = np.asarray([
        math.sqrt(
            max(float(item["classified_rows"]), 0.0)
            + max(float(item["classification_variance"]), 0.0)
        ) / q1_area / float(width)
        for item, width in zip(q1_counts["bins"], widths, strict=True)
    ], dtype=np.float64)

    try:
        q1_region = fit_straight_region(
            centres, q1_density, q1_sigma,
            minimum_span_mag=2.5, minimum_r_squared=0.99,
        )
    except ValueError as exc:
        raise ValueError(
            "Q1 PHZ_STAR_PROB VIS counts have no 2.5-mag straight region "
            "at 0.1-mag resolution with R² >= 0.99"
        ) from exc
    law = StraightMagnitudeLaw(
        slope=q1_region.slope,
        intercept=q1_region.intercept,
        mag_bright=float(Config.STAR_MAG_BRIGHT),
        mag_faint=float(Config.STAR_MAG_FAINT),
        fit_bright=float(centres[q1_region.start]),
        fit_faint=float(centres[q1_region.stop - 1]),
        covariance=(
            (float(q1_region.covariance[0, 0]), float(q1_region.covariance[0, 1])),
            (float(q1_region.covariance[1, 0]), float(q1_region.covariance[1, 1])),
        ),
        r_squared=q1_region.r_squared,
        rms_log10_density=q1_region.rms,
        source=(
            "straight region of the Euclid Q1 PHZ_STAR_PROB-weighted VIS "
            "counts; Gaia G_AB counts are a comparison only"
        ),
    )
    diagnostics: dict[str, Any] = {
        "q1": {
            "band": "Euclid VIS",
            "bin_width_mag": float(np.median(widths)),
            "fit_bright": float(centres[q1_region.start]),
            "fit_faint": float(centres[q1_region.stop - 1]),
            "slope": float(q1_region.slope),
            "intercept": float(q1_region.intercept),
            "r_squared": float(q1_region.r_squared),
            "rms_log10_density": float(q1_region.rms),
        },
        "gaia": None,
    }
    # Comparison: Gaia's own straight region and slope. It never enters the
    # law, so a Gaia sample without a clean straight region only loses the
    # comparison.
    try:
        gaia_region = fit_straight_region(
            gaia_centres, gaia_density, gaia_sigma,
            minimum_span_mag=2.5, minimum_r_squared=0.99,
        )
    except ValueError:
        return law, diagnostics
    slope_sigma = math.sqrt(
        max(float(gaia_region.covariance[0, 0]), 0.0)
        + max(float(q1_region.covariance[0, 0]), 0.0)
    )
    diagnostics["gaia"] = {
        "band": "Gaia G_AB",
        "role": "comparison only",
        "bin_width_mag": GAIA_BIN_WIDTH_MAG,
        "fit_bright": float(gaia_centres[gaia_region.start]),
        "fit_faint": float(gaia_centres[gaia_region.stop - 1]),
        "slope": float(gaia_region.slope),
        "intercept": float(gaia_region.intercept),
        "r_squared": float(gaia_region.r_squared),
        "rms_log10_density": float(gaia_region.rms),
        "slope_difference_sigma": (
            (float(gaia_region.slope) - float(q1_region.slope)) / slope_sigma
            if slope_sigma > 0.0 else None
        ),
    }
    return law, diagnostics
