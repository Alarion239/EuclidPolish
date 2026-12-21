"""The curves of the fitted galaxy population."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish_lab.population.calibration.galaxy_candidate import (
    joint_galaxy_candidate,
    joint_galaxy_state,
)
from euclid_polish_lab.population.distributions.curves import SourceCurves, normalized_density

_LAW_KIND = "continuous_three_slope_bright_bridge_main_flat_faint_counts"
#: What :func:`~euclid_polish_lab.population.distributions.survey.observed_support` can say about the counts.
_SUPPORT_KEYS = (
    "trust_boundary",
    "observed_density_cap_arcmin2_mag",
    "observed_density_cap_magnitude",
    "observed_cumulative_density_to_boundary_arcmin2",
    "observed_cumulative_density_all_queried_bins_arcmin2",
)


def read_fitted(survey_counts: dict[str, Any]) -> SourceCurves:
    """Curves of the fitted population, or why they cannot be drawn.

    Parameters
    ----------
    survey_counts : dict
        The curve of the 2 FWHM counts of the survey; what it says about their depth is repeated on the
        curve of the fit. Empty when there are no counts.
    """
    candidate = joint_galaxy_candidate()
    if not candidate:
        return SourceCurves.unavailable("Fit the Euclid VIS 2FWHM × Sérsic Rₑ model first.")
    try:
        counts = _count_law_curve(candidate)
        radii = _RadiusDensities.from_candidate(candidate)
        surface_density = float(candidate["generation"]["surface_density_arcmin2"])
        radius_curves = radii.curves(surface_density)
    except (KeyError, TypeError, ValueError) as exc:
        return SourceCurves.unavailable(f"Fit artifact cannot be reconstructed: {exc}")
    counts.update(copy.deepcopy({key: survey_counts[key] for key in _SUPPORT_KEYS if key in survey_counts}))
    state = joint_galaxy_state()
    return SourceCurves(
        summary={
            "available": True,
            "version": candidate.get("version"),
            "fingerprint": candidate.get("fingerprint"),
            "validated": bool(candidate.get("validated")),
            "is_active": bool(state.get("is_active")),
            "active_fingerprint": (state.get("active") or {}).get("fingerprint"),
            "detail": (
                "Euclid continuous three-segment bright bridge/main/flat "
                "brightness × one straight truncated-Gaussian "
                "circularized-Sérsic-radius fit with no radius tail or break; "
                f"counts flatten at VIS {counts['generation_break_magnitude']:.2f}"
            ),
        },
        brightness={"generator_vis_f2": counts},
        radii=radius_curves,
    )


def _count_law_curve(candidate: dict[str, Any]) -> dict[str, Any]:
    """The counts that the generator draws from."""
    law, generation = candidate["magnitude_law"], candidate["generation"]
    if law.get("kind") != _LAW_KIND:
        raise ValueError("candidate does not use the v11 magnitude law")
    bright_joins = [float(value) for value in law["bright_join_magnitudes"]]
    bright_slopes = [float(value) for value in law["bright_slopes"]]
    if len(bright_joins) != 3 or len(bright_slopes) != 3:
        raise ValueError("candidate bright bridge must have three segments")
    plot = candidate["magnitude_plot"]["generation_law"]
    density_cap = float(generation["differential_density_cap_arcmin2_mag"])
    fitted = candidate["fitted_magnitude_law"]
    return {
        "x": np.asarray(plot["x"], dtype=np.float64).tolist(),
        "density": np.asarray(plot["density"], dtype=np.float64).tolist(),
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
            f"the observed Q1 maximum of {density_cap:g} objects / arcmin2 / mag"
        ),
        "default_on": True,
        "fit_interval": [float(fitted["fit_bright"]), float(fitted["fit_faint"])],
        "generation_interval": [
            float(generation["vis_magnitude_min"]), float(generation["vis_magnitude_max"])],
        "generation_bright_join_magnitudes": bright_joins,
        "generation_bright_slopes": bright_slopes,
        "generation_main_slope": float(law["straight_law"]["slope"]),
        "generation_break_magnitude": float(generation["break_magnitude"]),
        "generation_density_cap_arcmin2_mag": density_cap,
    }


@dataclass(frozen=True)
class _RadiusDensities:
    """The fitted distribution of the radii, over all generated galaxies and over those of the survey."""

    log_radius: np.ndarray
    generated: np.ndarray
    survey_weighted: np.ndarray
    width: np.ndarray

    @classmethod
    def from_candidate(cls, candidate: dict[str, Any]) -> _RadiusDensities:
        plot, law = candidate["plots"]["radius"], candidate["radius_law"]
        x, generated, survey_weighted = (
            np.asarray(plot[key], dtype=np.float64) for key in ("x", "density", "q1_weighted_density"))
        low, high = float(law["log_radius_min"]), float(law["log_radius_max"])
        if (
            x.ndim != 1
            or x.size < 2
            or generated.shape != x.shape
            or survey_weighted.shape != x.shape
            or not np.all(np.diff(x) > 0.0)
            or not low < x[0] < x[-1] < high
        ):
            raise ValueError("radius grid is malformed")
        edges = np.concatenate(([low], 0.5 * (x[:-1] + x[1:]), [high]))
        return cls(x, generated, survey_weighted, np.diff(edges))

    def curves(self, surface_density: float) -> dict[str, dict[str, Any]]:
        shared = {"x": self.log_radius.tolist(), "source": "fit", "units": "arcsec"}
        shape = {**shared, "radius_type": "half_light_shape",
                 "normalization": "probability_density", "default_on": True}
        return {
            "fit_re": {
                **shared,
                "density": self.generated.tolist(),
                "weighted_count": surface_density,
                "definition": (
                    "nominal continuous-space circularized Euclid Sérsic Rₑ generated "
                    "by the joint fit marginalized over VIS 2FWHM brightness; not "
                    "remeasured after TNG pixel rendering"
                ),
                "label": "Generator · circularized Euclid Sérsic Rₑ",
                "radius_type": "half_light",
                "normalization": "surface_density",
                "default_on": False,
            },
            "fit_re_q1_weighted_shape": {
                **shape,
                "density": normalized_density(self.survey_weighted, self.width).tolist(),
                "weighted_count": float(np.sum(self.survey_weighted * self.width)),
                "definition": (
                    "candidate straight truncated-Gaussian circularized Sérsic Rₑ "
                    "law weighted by the clean Q1 VIS 2FWHM magnitude brackets, "
                    "then normalized to unit probability"
                ),
                "label": "Candidate · Q1-magnitude-weighted circularized Sérsic Rₑ",
            },
            "fit_re_full_generation_shape": {
                **shape,
                "density": normalized_density(self.generated, self.width).tolist(),
                "weighted_count": surface_density,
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
            },
        }
