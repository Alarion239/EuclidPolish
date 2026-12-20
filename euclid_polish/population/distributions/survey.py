"""Counts and sizes of the galaxies that the archive counted over the whole survey."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from euclid_polish.population.distributions.curves import normalized_density
from euclid_polish.population.survey.galaxy_counts import (
    read_q1_galaxy_aperture_counts,
    read_q1_galaxy_aperture_fit,
)
from euclid_polish.population.survey.galaxy_sizes import read_q1_galaxy_radius_statistics


def _observed_count_support(
    bins: list[dict[str, Any]],
    trust_boundary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return the measured peak and cumulative Q1 density support."""
    if not bins:
        return {}
    lower = np.asarray([float(item["mag_lo"]) for item in bins])
    upper = np.asarray([float(item["mag_hi"]) for item in bins])
    density = np.asarray([
        float(item["density_arcmin2_mag"]) for item in bins
    ])
    valid = (
        np.isfinite(lower)
        & np.isfinite(upper)
        & np.isfinite(density)
        & (upper > lower)
        & (density >= 0.0)
    )
    if not np.any(valid):
        return {}
    lower, upper, density = lower[valid], upper[valid], density[valid]
    centers = 0.5 * (lower + upper)
    peak = int(np.argmax(density))
    result: dict[str, Any] = {
        "observed_density_cap_arcmin2_mag": float(density[peak]),
        "observed_density_cap_magnitude": float(centers[peak]),
        "observed_cumulative_density_all_queried_bins_arcmin2": float(
            np.sum(density * (upper - lower))
        ),
    }
    if trust_boundary is not None:
        boundary = float(trust_boundary["magnitude"])
        supported_width = np.maximum(
            0.0, np.minimum(upper, boundary) - lower,
        )
        result["observed_cumulative_density_to_boundary_arcmin2"] = float(
            np.sum(density * supported_width)
        )
        result["trust_boundary"] = copy.deepcopy(trust_boundary)
    return result


def read_survey_counts(parameters: dict[str, Any]) -> dict[str, Any]:
    """Add progressive Q1 MER+PHZ aperture counts to brightness curves."""
    try:
        payload = read_q1_galaxy_aperture_counts()
    except ValueError:
        return {
            "available": False,
            "detail": "Query Q1 MER + PHZ aperture counts across VIS 14–28.",
        }

    selection = str(payload["selection"])
    mer_f2 = parameters["magnitude"]["photometry_series"].get(
        "mer_vis_2fwhm", {},
    )
    trust_boundary = mer_f2.get("trust_boundary")
    f2_support: dict[str, Any] = {}
    for key, aperture in payload["apertures"].items():
        bins = aperture["bins"]
        if not bins:
            continue
        curve = {
            "x": [
                0.5 * (float(item["mag_lo"]) + float(item["mag_hi"]))
                for item in bins
            ],
            "density": [float(item["density_arcmin2_mag"]) for item in bins],
            "weighted_count": float(aperture["expected_galaxies"]),
            "definition": "PHZ-probability-weighted hard-MER galaxy counts",
            "label": f"Q1 MER + PHZ galaxies · {aperture['label']}",
            "survey": "euclid",
            "band": "Euclid VIS",
            "estimator": aperture["estimator"],
            "selection": selection,
            "default_on": key == "f2",
        }
        if key == "f2":
            f2_support = _observed_count_support(bins, trust_boundary)
            curve.update(copy.deepcopy(f2_support))
        parameters["magnitude"]["photometry_series"][f"q1_vis_{key}"] = curve
    fitted_apertures: set[str] = set()
    try:
        fitted = read_q1_galaxy_aperture_fit()
    except ValueError:
        fitted = None
    if fitted:
        for key, curve in fitted["apertures"].items():
            fitted_apertures.add(key)
            fit_curve = {
                "x": [float(value) for value in curve["x"]],
                "density": [float(value) for value in curve["density"]],
                "weighted_count": float(
                    payload["apertures"][key]["expected_galaxies"]
                ),
                "definition": (
                    "straight log-density fit to the automatically selected "
                    "Q1 MER + PHZ 2FWHM count region"
                ),
                "label": f"Q1 fitted · {curve['label']}",
                "survey": "fit",
                "band": "Euclid VIS",
                "estimator": (
                    f"{curve['estimator']}; straight log-density law"
                ),
                "selection": str(fitted["scope"]),
                "default_on": key == "f2",
                "fit_interval": [
                    float(curve["law"]["fit_bright"]),
                    float(curve["law"]["fit_faint"]),
                ],
                "sampling_interval": [
                    float(curve["law"]["mag_bright"]),
                    float(curve["law"]["mag_faint"]),
                ],
                "extrapolated_interval": [
                    float(value)
                    for value in curve["extrapolated_faint_interval"]
                ],
            }
            if key == "f2":
                fit_curve.update(copy.deepcopy(f2_support))
            parameters["magnitude"]["photometry_series"][
                f"q1_fit_vis_{key}"
            ] = fit_curve
    return {
        "available": True,
        "footprint_area_deg2": float(payload["footprint_area_deg2"]),
        "bright": float(payload["bright"]),
        "faint": float(payload["faint"]),
        "bin_width": float(payload["bin_width"]),
        "bins": int(len(payload["edges"]) - 1),
        "query_count": int(payload["query_count"]),
        "completed_queries": int(payload["completed_queries"]),
        "total_queries": int(payload["total_queries"]),
        "complete": bool(payload["complete"]),
        "phases_completed": int(payload["phases_completed"]),
        "phase_count": int(payload["phase_count"]),
        "fit_available": bool(fitted_apertures),
        "fitted_apertures": sorted(fitted_apertures),
        "selection": selection,
        "aperture_counts": {
            key: float(aperture["expected_galaxies"])
            for key, aperture in payload["apertures"].items()
        },
        "detail": "progressive Q1 MER + PHZ bright-galaxy aperture counts",
    }


def read_survey_sizes(parameters: dict[str, Any]) -> dict[str, Any]:
    """Use only aggregate Q1 brackets for the fitted circularized radius."""
    radius_parameter = parameters["radius"]
    radius_series = radius_parameter["radius_series"]
    # An old field/cone catalogue may still provide detection and Kron
    # diagnostics, but it must never masquerade as the fitted Sersic sample.
    radius_series.pop("euclid_sersic_re", None)
    radius_series.pop("euclid_sersic_re_shape", None)
    radius_parameter["radius_missing"] = [
        message for message in radius_parameter["radius_missing"]
        if "Sersic" not in message and "Sérsic" not in message
    ]
    try:
        payload = read_q1_galaxy_radius_statistics()
    except ValueError:
        radius_parameter["radius_missing"].append(
            "Press Query MER + PHZ to cache aggregate VIS 2FWHM x "
            "circularized-Sersic-R_e brackets. Random population cones are "
            "not used."
        )
        return {
            "available": False,
            "detail": "Query aggregate Q1 circularized-radius brackets.",
        }
    bins = payload["radius_bins"]
    x = [
        0.5 * (
            math.log10(float(item["radius_lo_arcsec"]))
            + math.log10(float(item["radius_hi_arcsec"]))
        )
        for item in bins
    ]
    density = np.asarray([
        float(item["density_arcmin2_dex"]) for item in bins
    ], dtype=np.float64)
    log_radius_width = np.asarray([
        math.log10(float(item["radius_hi_arcsec"]))
        - math.log10(float(item["radius_lo_arcsec"]))
        for item in bins
    ], dtype=np.float64)
    shape = normalized_density(density, log_radius_width)
    weighted_count = float(sum(
        float(item["expected_radii"]) for item in bins
    ))
    radius_series["euclid_sersic_re"] = {
        "x": x,
        "density": density.tolist(),
        "weighted_count": weighted_count,
        "definition": (
            "aggregate science-clean Q1 MER morphology circularized VIS "
            "Sersic effective-radius brackets, R_e,circ = R_e,major sqrt(q); "
            "weighted by PHZ_GAL_PROB"
        ),
        "label": "Q1 PHZ/MER · circularized VIS Sersic R_e",
        "source": "euclid",
        "radius_type": "half_light",
        "units": "arcsec",
        "normalization": "surface_density",
        "default_on": False,
    }
    radius_series["euclid_sersic_re_shape"] = {
        "x": x,
        "density": shape.tolist(),
        "weighted_count": weighted_count,
        "definition": (
            "science-clean Q1 circularized VIS Sérsic Rₑ marginal, "
            "normalized to unit probability over log-radius"
        ),
        "label": "Q1 clean · normalized circularized Sérsic Rₑ shape",
        "source": "euclid",
        "radius_type": "half_light_shape",
        "units": "arcsec",
        "normalization": "probability_density",
        "default_on": True,
    }
    return {
        "available": True,
        "complete": bool(payload["complete"]),
        "completed_queries": int(payload["completed_queries"]),
        "total_queries": int(payload["total_queries"]),
        "magnitude_brackets": len(payload["magnitude_bins"]),
        "radius_brackets": len(bins),
        "footprint_area_deg2": float(payload["footprint_area_deg2"]),
        "selection": str(payload["selection"]),
        "acquisition": str(payload["acquisition"]),
        "detail": (
            "aggregate Q1 VIS 2FWHM x cleaned circularized-Sersic-R_e "
            "statistics"
        ),
    }
