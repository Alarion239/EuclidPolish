"""The curves of the fitted galaxy population."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from euclid_polish.population.calibration.galaxy_candidate import joint_galaxy_candidate, joint_galaxy_state
from euclid_polish.population.distributions.curves import normalized_density


def read_fitted(parameters: dict[str, Any]) -> dict[str, Any]:
    photometry_series = parameters["magnitude"]["photometry_series"]
    photometry_series.pop("generator_vis_f2", None)
    radius_series = parameters["radius"]["radius_series"]
    for key in [
        item for item, curve in radius_series.items()
        if item.startswith("fit_re") or curve.get("source") == "fit"
    ]:
        del radius_series[key]
    source = joint_galaxy_candidate()
    if not source:
        return {
            "available": False,
            "detail": "Fit the Euclid VIS 2FWHM × Sérsic Rₑ model first.",
        }
    try:
        radius_plot = source["plots"]["radius"]
        radius_x = np.asarray(radius_plot["x"], dtype=np.float64)
        radius_density = np.asarray(radius_plot["density"], dtype=np.float64)
        q1_weighted_radius_density = np.asarray(
            radius_plot["q1_weighted_density"], dtype=np.float64,
        )
        radius_law = source["radius_law"]
        radius_min = float(radius_law["log_radius_min"])
        radius_max = float(radius_law["log_radius_max"])
        generation_plot = source["magnitude_plot"]["generation_law"]
        generation_x = np.asarray(generation_plot["x"], dtype=np.float64)
        generation_density = np.asarray(
            generation_plot["density"], dtype=np.float64,
        )
        generation = source["generation"]
        generation_interval = [
            float(generation["vis_magnitude_min"]),
            float(generation["vis_magnitude_max"]),
        ]
        density_cap = float(
            generation["differential_density_cap_arcmin2_mag"]
        )
        break_magnitude = float(generation["break_magnitude"])
        magnitude_law = source["magnitude_law"]
        if magnitude_law.get("kind") != (
            "continuous_three_slope_bright_bridge_main_flat_faint_counts"
        ):
            raise ValueError("candidate does not use the v11 magnitude law")
        bright_join_magnitudes = [
            float(value) for value in magnitude_law["bright_join_magnitudes"]
        ]
        bright_slopes = [
            float(value) for value in magnitude_law["bright_slopes"]
        ]
        if len(bright_join_magnitudes) != 3 or len(bright_slopes) != 3:
            raise ValueError("candidate bright bridge must have three segments")
        main_slope = float(magnitude_law["straight_law"]["slope"])
    except (KeyError, TypeError, ValueError) as exc:
        return {"available": False, "detail": f"Fit artifact cannot be reconstructed: {exc}"}
    if (
        radius_x.ndim != 1
        or radius_x.size < 2
        or radius_density.shape != radius_x.shape
        or q1_weighted_radius_density.shape != radius_x.shape
        or not np.all(np.diff(radius_x) > 0.0)
        or not radius_min < radius_x[0] < radius_x[-1] < radius_max
    ):
        return {
            "available": False,
            "detail": "Fit artifact cannot be reconstructed: radius grid is malformed",
        }
    radius_edges = np.empty(radius_x.size + 1, dtype=np.float64)
    radius_edges[0] = radius_min
    radius_edges[-1] = radius_max
    radius_edges[1:-1] = 0.5 * (radius_x[:-1] + radius_x[1:])
    radius_width = np.diff(radius_edges)
    try:
        full_radius_shape = normalized_density(radius_density, radius_width)
        q1_weighted_radius_shape = normalized_density(
            q1_weighted_radius_density, radius_width,
        )
    except ValueError as exc:
        return {
            "available": False,
            "detail": f"Fit artifact cannot be reconstructed: {exc}",
        }
    photometry_series["generator_vis_f2"] = {
        "x": generation_x.tolist(),
        "density": generation_density.tolist(),
        "weighted_count": float(generation["surface_density_arcmin2"]),
        "definition": (
            "generation law: three fitted continuous bright-bridge segments "
            "ending at fixed joins, followed by the main Q1 VIS 2FWHM line "
            "and a plateau at the observed Q1 differential-density maximum "
            "through VIS 29"
        ),
        "label": "Generator · three-segment bright bridge + main + flat",
        "survey": "generation",
        "band": "Euclid VIS",
        "estimator": "2FWHM aperture magnitude; generated count law",
        "selection": (
            "Q1 MER + PHZ galaxy fit; faint differential density held at "
            "the observed Q1 maximum of "
            f"{density_cap:g} objects / arcmin2 / mag"
        ),
        "default_on": True,
        "fit_interval": [
            float(source["fitted_magnitude_law"]["fit_bright"]),
            float(source["fitted_magnitude_law"]["fit_faint"]),
        ],
        "generation_interval": generation_interval,
        "generation_bright_join_magnitudes": bright_join_magnitudes,
        "generation_bright_slopes": bright_slopes,
        "generation_main_slope": main_slope,
        "generation_break_magnitude": break_magnitude,
        "generation_density_cap_arcmin2_mag": density_cap,
    }
    q1_support = photometry_series.get("q1_vis_f2", {})
    for key in (
        "trust_boundary",
        "observed_density_cap_arcmin2_mag",
        "observed_density_cap_magnitude",
        "observed_cumulative_density_to_boundary_arcmin2",
        "observed_cumulative_density_all_queried_bins_arcmin2",
    ):
        if key in q1_support:
            photometry_series["generator_vis_f2"][key] = copy.deepcopy(
                q1_support[key]
            )
    radius_series["fit_re"] = {
        "x": radius_x.tolist(),
        "density": radius_density.tolist(),
        "weighted_count": float(source["generation"]["surface_density_arcmin2"]),
        "definition": (
            "nominal continuous-space circularized Euclid Sérsic Rₑ generated "
            "by the joint fit marginalized over VIS 2FWHM brightness; not "
            "remeasured after TNG pixel rendering"
        ),
        "label": "Generator · circularized Euclid Sérsic Rₑ",
        "source": "fit",
        "radius_type": "half_light",
        "units": "arcsec",
        "normalization": "surface_density",
        "default_on": False,
    }
    radius_series["fit_re_q1_weighted_shape"] = {
        "x": radius_x.tolist(),
        "density": q1_weighted_radius_shape.tolist(),
        "weighted_count": float(np.sum(
            q1_weighted_radius_density * radius_width
        )),
        "definition": (
            "candidate straight truncated-Gaussian circularized Sérsic Rₑ "
            "law weighted by the clean Q1 VIS 2FWHM magnitude brackets, "
            "then normalized to unit probability"
        ),
        "label": (
            "Candidate · Q1-magnitude-weighted circularized Sérsic Rₑ"
        ),
        "source": "fit",
        "radius_type": "half_light_shape",
        "units": "arcsec",
        "normalization": "probability_density",
        "default_on": True,
    }
    radius_series["fit_re_full_generation_shape"] = {
        "x": radius_x.tolist(),
        "density": full_radius_shape.tolist(),
        "weighted_count": float(source["generation"]["surface_density_arcmin2"]),
        "definition": (
            "candidate straight truncated-Gaussian circularized Sérsic Rₑ "
            "law marginalized over the complete VIS 14-29 generation law, "
            "including the flat faint extension, then normalized to unit "
            "probability"
        ),
        "label": (
            "Candidate · full-generation circularized Sérsic Rₑ "
            "(faint extension)"
        ),
        "source": "fit",
        "radius_type": "half_light_shape",
        "units": "arcsec",
        "normalization": "probability_density",
        "default_on": True,
    }
    state = joint_galaxy_state()
    return {
        "available": True,
        "version": source.get("version"),
        "fingerprint": source.get("fingerprint"),
        "validated": bool(source.get("validated")),
        "is_active": bool(state.get("is_active")),
        "active_fingerprint": ((state.get("active") or {}).get("fingerprint")),
        "detail": (
            "Euclid continuous three-segment bright bridge/main/flat "
            "brightness × one straight truncated-Gaussian "
            "circularized-Sérsic-radius fit with no radius tail or break; "
            f"counts flatten at VIS {break_magnitude:.2f}"
        ),
    }
