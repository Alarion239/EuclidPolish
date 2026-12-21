"""Counts and sizes of the galaxies that the archive counted over the whole survey."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from euclid_polish_lab.population.distributions.curves import SourceCurves, normalized_density
from euclid_polish_lab.population.survey.galaxy_counts import (
    read_q1_galaxy_aperture_counts,
    read_q1_galaxy_aperture_fit,
)
from euclid_polish_lab.population.survey.galaxy_sizes import read_q1_galaxy_radius_statistics


def observed_support(
    bins: list[dict[str, Any]], trust_boundary: dict[str, Any] | None,
) -> dict[str, Any]:
    """How far the counts reach: their peak, their sum, and their sum down to the depth of the survey.

    Parameters
    ----------
    bins : list of dict
        Counts with ``mag_lo``, ``mag_hi`` and ``density_arcmin2_mag``.
    trust_boundary : dict or None
        The depth of the survey, with its ``magnitude``.
    """
    lower = np.asarray([float(item["mag_lo"]) for item in bins])
    upper = np.asarray([float(item["mag_hi"]) for item in bins])
    density = np.asarray([float(item["density_arcmin2_mag"]) for item in bins])
    valid = (
        np.isfinite(lower) & np.isfinite(upper) & np.isfinite(density)
        & (upper > lower) & (density >= 0.0)
    )
    if not np.any(valid):
        return {}
    lower, upper, density = lower[valid], upper[valid], density[valid]
    peak = int(np.argmax(density))
    support: dict[str, Any] = {
        "observed_density_cap_arcmin2_mag": float(density[peak]),
        "observed_density_cap_magnitude": float((0.5 * (lower + upper))[peak]),
        "observed_cumulative_density_all_queried_bins_arcmin2": float(np.sum(density * (upper - lower))),
    }
    if trust_boundary is not None:
        boundary = float(trust_boundary["magnitude"])
        supported_width = np.maximum(0.0, np.minimum(upper, boundary) - lower)
        support["observed_cumulative_density_to_boundary_arcmin2"] = float(np.sum(density * supported_width))
        support["trust_boundary"] = copy.deepcopy(trust_boundary)
    return support


def read_survey_counts(trust_boundary: dict[str, Any] | None) -> SourceCurves:
    """The aperture counts that are complete so far, and the line fitted to them.

    Parameters
    ----------
    trust_boundary : dict or None
        The depth of the 2 FWHM aperture, as the census measures it.
    """
    try:
        payload = read_q1_galaxy_aperture_counts()
    except ValueError:
        return SourceCurves.unavailable("Query Q1 MER + PHZ aperture counts across VIS 14–28.")
    apertures = payload["apertures"]
    support = observed_support(apertures["f2"]["bins"], trust_boundary)
    curves = {
        f"q1_vis_{key}": _count_curve(
            aperture, str(payload["selection"]), support if key == "f2" else None)
        for key, aperture in apertures.items() if aperture["bins"]
    }
    try:
        fitted = read_q1_galaxy_aperture_fit()
    except ValueError:
        fitted = {"scope": "", "apertures": {}}
    for key, curve in fitted["apertures"].items():
        curves[f"q1_fit_vis_{key}"] = _fitted_count_curve(
            curve, float(apertures[key]["expected_galaxies"]), str(fitted["scope"]),
            support if key == "f2" else None)
    return SourceCurves(_count_summary(payload, sorted(fitted["apertures"])), brightness=curves)


def _count_curve(
    aperture: dict[str, Any], selection: str, support: dict[str, Any] | None,
) -> dict[str, Any]:
    """The counts in one aperture; the one with a ``support`` is shown at first."""
    bins = aperture["bins"]
    return {
        "x": [0.5 * (float(item["mag_lo"]) + float(item["mag_hi"])) for item in bins],
        "density": [float(item["density_arcmin2_mag"]) for item in bins],
        "weighted_count": float(aperture["expected_galaxies"]),
        "definition": "PHZ-probability-weighted hard-MER galaxy counts",
        "label": f"Q1 MER + PHZ galaxies · {aperture['label']}",
        "survey": "euclid",
        "band": "Euclid VIS",
        "estimator": aperture["estimator"],
        "selection": selection,
        "default_on": support is not None,
        **copy.deepcopy(support or {}),
    }


def _fitted_count_curve(
    curve: dict[str, Any], expected_galaxies: float, scope: str, support: dict[str, Any] | None,
) -> dict[str, Any]:
    law = curve["law"]
    return {
        "x": [float(value) for value in curve["x"]],
        "density": [float(value) for value in curve["density"]],
        "weighted_count": expected_galaxies,
        "definition": (
            "straight log-density fit to the automatically selected "
            "Q1 MER + PHZ 2FWHM count region"
        ),
        "label": f"Q1 fitted · {curve['label']}",
        "survey": "fit",
        "band": "Euclid VIS",
        "estimator": f"{curve['estimator']}; straight log-density law",
        "selection": scope,
        "default_on": support is not None,
        "fit_interval": [float(law["fit_bright"]), float(law["fit_faint"])],
        "sampling_interval": [float(law["mag_bright"]), float(law["mag_faint"])],
        "extrapolated_interval": [float(value) for value in curve["extrapolated_faint_interval"]],
        **copy.deepcopy(support or {}),
    }


def _count_summary(payload: dict[str, Any], fitted_apertures: list[str]) -> dict[str, Any]:
    return {
        "available": True,
        "footprint_area_deg2": float(payload["footprint_area_deg2"]),
        "bright": float(payload["bright"]),
        "faint": float(payload["faint"]),
        "bin_width": float(payload["bin_width"]),
        "bins": len(payload["edges"]) - 1,
        "query_count": int(payload["query_count"]),
        "completed_queries": int(payload["completed_queries"]),
        "total_queries": int(payload["total_queries"]),
        "complete": bool(payload["complete"]),
        "phases_completed": int(payload["phases_completed"]),
        "phase_count": int(payload["phase_count"]),
        "fit_available": bool(fitted_apertures),
        "fitted_apertures": fitted_apertures,
        "selection": str(payload["selection"]),
        "aperture_counts": {
            key: float(aperture["expected_galaxies"]) for key, aperture in payload["apertures"].items()
        },
        "detail": "progressive Q1 MER + PHZ bright-galaxy aperture counts",
    }


def read_survey_sizes() -> SourceCurves:
    """The distribution of the Sérsic radii the size law is fitted to, as a density and as a shape."""
    try:
        payload = read_q1_galaxy_radius_statistics()
    except ValueError:
        return SourceCurves.unavailable(
            "Query aggregate Q1 circularized-radius brackets.",
            missing_radii=[
                "Press Query MER + PHZ to cache aggregate VIS 2FWHM x "
                "circularized-Sersic-R_e brackets. Random population cones are "
                "not used."
            ],
        )
    bins = payload["radius_bins"]
    low = [math.log10(float(item["radius_lo_arcsec"])) for item in bins]
    high = [math.log10(float(item["radius_hi_arcsec"])) for item in bins]
    density = np.asarray([float(item["density_arcmin2_dex"]) for item in bins], dtype=np.float64)
    shape = normalized_density(density, np.asarray(high) - np.asarray(low))
    shared = {
        "x": [0.5 * (start + stop) for start, stop in zip(low, high, strict=True)],
        "weighted_count": float(sum(float(item["expected_radii"]) for item in bins)),
        "source": "euclid",
        "units": "arcsec",
    }
    return SourceCurves(
        summary={
            "available": True,
            "complete": bool(payload["complete"]),
            "completed_queries": int(payload["completed_queries"]),
            "total_queries": int(payload["total_queries"]),
            "magnitude_brackets": len(payload["magnitude_bins"]),
            "radius_brackets": len(bins),
            "footprint_area_deg2": float(payload["footprint_area_deg2"]),
            "selection": str(payload["selection"]),
            "acquisition": str(payload["acquisition"]),
            "detail": "aggregate Q1 VIS 2FWHM x cleaned circularized-Sersic-R_e statistics",
        },
        radii={
            "euclid_sersic_re": {
                **shared,
                "density": density.tolist(),
                "definition": (
                    "aggregate science-clean Q1 MER morphology circularized VIS "
                    "Sersic effective-radius brackets, R_e,circ = R_e,major sqrt(q); "
                    "weighted by PHZ_GAL_PROB"
                ),
                "label": "Q1 PHZ/MER · circularized VIS Sersic R_e",
                "radius_type": "half_light",
                "normalization": "surface_density",
                "default_on": False,
            },
            "euclid_sersic_re_shape": {
                **shared,
                "density": shape.tolist(),
                "definition": (
                    "science-clean Q1 circularized VIS Sérsic Rₑ marginal, "
                    "normalized to unit probability over log-radius"
                ),
                "label": "Q1 clean · normalized circularized Sérsic Rₑ shape",
                "radius_type": "half_light_shape",
                "normalization": "probability_density",
                "default_on": True,
            },
        },
    )
