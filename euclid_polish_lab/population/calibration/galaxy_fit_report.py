"""Curves and diagnostics that show how a galaxy fit describes the Q1 survey."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.sky.generation.priors.euclid_galaxy_prior import (
    ConditionalApertureFWHMDistribution,
    ConditionalRadiusLaw,
    joint_density_grid,
)
from euclid_polish.sky.generation.priors.magnitude_law import ContinuousBrightBridgeFaintCappedMagnitudeLaw
from euclid_polish_lab.population.calibration.galaxy_survey import GalaxySurvey, SizeHistograms

_COLOR_DIAGNOSTICS = (
    "magnitude_edges",
    "observed_ratio_variance_by_magnitude",
    "noise_ratio_variance_by_magnitude",
    "sfr_valid_weight_fraction_by_magnitude",
    "leaf_count_by_tree",
    "median_leaf_rows_by_tree",
)


@dataclass(frozen=True)
class GalaxyFit:
    """The fitted laws of the galaxy population."""

    magnitude_law: ContinuousBrightBridgeFaintCappedMagnitudeLaw
    bright_diagnostics: dict[str, Any]
    radius_law: ConditionalRadiusLaw
    aperture_fwhm: ConditionalApertureFWHMDistribution
    color_model: dict[str, Any]
    color_diagnostics: dict[str, Any]


def plots(survey: GalaxySurvey, fit: GalaxyFit) -> dict[str, Any]:
    """The ``magnitude_plot`` and ``plots`` sections of the artifact."""
    modeled_radius_density = _q1_weighted_radius_density(survey, fit.radius_law)
    return {
        "magnitude_plot": _magnitude_plot(survey, fit),
        "plots": {
            "radius": _radius_plot(survey, fit, modeled_radius_density),
            "conditional_radius": _conditional_radius_plot(survey.sizes, fit.radius_law),
            "conditional_aperture_fwhm": _aperture_fwhm_plot(survey.sizes, fit.aperture_fwhm),
            "conditional_colors": _color_plot(fit),
            "fit_diagnostics": {
                "conditional_cross_entropy": _conditional_cross_entropy(survey.sizes, fit.radius_law),
                "q1_marginal_total_variation": _marginal_total_variation(survey, modeled_radius_density),
                **_generation_diagnostics(fit),
                "q1_fraction_fainter_than_radius_fit": _q1_fraction_beyond_fit(survey.sizes, fit.radius_law),
                **fit.bright_diagnostics,
            },
        },
    }


def _magnitude_plot(survey: GalaxySurvey, fit: GalaxyFit) -> dict[str, Any]:
    law, fitted = fit.magnitude_law, survey.fitted_magnitude_law
    generation_x = _magnitudes(law, 301, law.break_magnitude)
    return {
        "label": "Q1 MER + PHZ VIS 2FWHM",
        "law": {
            "x": list(survey.fitted_curve["x"]),
            "density": list(survey.fitted_curve["density"]),
        },
        "generation_law": {
            "x": generation_x.tolist(),
            "density": law.density(generation_x).tolist(),
        },
        "observed": {
            "x": survey.counts.magnitude.tolist(),
            "density": survey.counts.density.tolist(),
        },
        "observed_support": {
            "turnover_magnitude": survey.counts.peak_magnitude,
            "peak_differential_density_arcmin2_mag": survey.counts.peak_density,
            "density_cap_policy": (
                "hold the generation law at the maximum observed Q1 VIS 2FWHM differential density"),
        },
        "fit_interval": [fitted.fit_bright, fitted.fit_faint],
        "fitted_law_interval": [fitted.mag_bright, fitted.mag_faint],
        "generation_interval": [law.mag_bright, law.mag_faint],
        "continuous_bright_interval": [law.mag_bright, law.bright_join_magnitudes[-1]],
        "bright_join_magnitudes": list(law.bright_join_magnitudes),
        "bright_slopes": list(law.bright_slopes),
        "bright_fit_diagnostics": fit.bright_diagnostics,
        "break_magnitude": law.break_magnitude,
        "differential_density_cap_arcmin2_mag": law.density_cap_arcmin2_mag,
        "extrapolated_interval": [float(survey.count_payload["faint"]), fitted.mag_faint],
    }


def _magnitudes(
    law: ContinuousBrightBridgeFaintCappedMagnitudeLaw, count: int, *extra: float,
) -> np.ndarray:
    """Evenly spaced magnitudes over the generated range, with the joins of the law added."""
    return np.unique(np.concatenate((
        np.linspace(law.mag_bright, law.mag_faint, count, dtype=np.float64),
        np.asarray([*law.bright_join_magnitudes, *extra], dtype=np.float64),
    )))


def _radius_plot(survey: GalaxySurvey, fit: GalaxyFit, q1_weighted_density: np.ndarray) -> dict[str, Any]:
    grid = joint_density_grid(
        fit.magnitude_law, fit.radius_law, log_radius_edges=survey.sizes.log_radius_edges)
    density = np.sum(grid["density"], axis=0) / np.diff(grid["log_radius_edges"])
    return {
        "x": grid["log_radius"].tolist(),
        "density": density.tolist(),
        "q1_weighted_density": q1_weighted_density.tolist(),
        "observed_density": _observed_radius_density(survey).tolist(),
        "unit": "objects / arcmin2 / dex",
        "model_semantics": (
            "nominal continuous-space circularized Euclid VIS "
            "Sersic R_e = R_e,major sqrt(q); TNG output pixels are "
            "not remeasured during generation"
        ),
    }


def _observed_radius_density(survey: GalaxySurvey) -> np.ndarray:
    return np.asarray(
        [float(item["density_arcmin2_dex"]) for item in survey.size_payload["radius_bins"]],
        dtype=np.float64)


def _q1_weighted_radius_density(survey: GalaxySurvey, law: ConditionalRadiusLaw) -> np.ndarray:
    """The radius density that the law predicts for the magnitudes of the Q1 galaxies."""
    sizes = survey.sizes
    probability = law.bin_probability(sizes.magnitude, sizes.log_radius_edges)
    by_magnitude = np.sum(sizes.expected_radii, axis=1)
    return (
        np.sum(by_magnitude[:, None] * probability, axis=0)
        / float(survey.size_payload["footprint_area_arcmin2"])
        / np.diff(sizes.log_radius_edges)
    )


def _conditional_radius_plot(sizes: SizeHistograms, law: ConditionalRadiusLaw) -> dict[str, Any]:
    edges = sizes.log_radius_edges
    model = law.mean(sizes.magnitude)
    fitted = sizes.magnitude[_fitted_rows(sizes, law)]
    return {
        "magnitude": sizes.magnitude.tolist(),
        "observed_mean_log10_arcsec": _row_means(sizes.expected_radii, 0.5 * (edges[:-1] + edges[1:])),
        "model_mean_log10_arcsec": model.tolist(),
        "model_core_low_log10_arcsec": (model - law.scatter_dex).tolist(),
        "model_core_high_log10_arcsec": (model + law.scatter_dex).tolist(),
        "fit_interval": [float(fitted[0]), float(fitted[-1])],
        "model_kind": "straight_truncated_gaussian_no_tail",
    }


def _aperture_fwhm_plot(
    sizes: SizeHistograms, distribution: ConditionalApertureFWHMDistribution,
) -> dict[str, Any]:
    edges = sizes.fwhm_edges
    return {
        "magnitude": sizes.magnitude.tolist(),
        "observed_mean_arcsec": _row_means(sizes.expected_fwhm, 0.5 * (edges[:-1] + edges[1:])),
        "model_mean_arcsec": distribution.mean(sizes.magnitude).tolist(),
        "model_kind": "empirical_mer_fwhm_given_vis_2fwhm_magnitude",
        "out_of_support_policy": distribution.out_of_support_policy,
    }


def _row_means(weights: np.ndarray, centers: np.ndarray) -> list[float | None]:
    """The weighted mean of each magnitude row; ``None`` for a row without galaxies."""
    totals = [float(np.sum(row)) for row in weights]
    return [
        float(np.sum(row * centers) / total) if total > 0.0 else None
        for row, total in zip(weights, totals, strict=True)
    ]


def _color_plot(fit: GalaxyFit) -> dict[str, Any]:
    trend = fit.color_diagnostics["mean_colors_by_magnitude"]
    return {
        "magnitude": list(trend["magnitude"]),
        "model_mean_vis_minus_y": list(trend["vis_minus_y"]),
        "model_mean_y_j": list(trend["y_minus_j"]),
        "model_mean_j_h": list(trend["j_minus_h"]),
        "model_kind": "conditional_color_sfr_forest_leaf_resampling",
        "deconvolution": fit.color_model["deconvolution"],
        **{name: fit.color_diagnostics[name] for name in _COLOR_DIAGNOSTICS},
    }


def _fitted_rows(sizes: SizeHistograms, law: ConditionalRadiusLaw) -> np.ndarray:
    """Which magnitude bins entered the fit of the radius law."""
    enough = np.sum(sizes.selected_radii, axis=1) >= law.fit_min_selected_per_magnitude_bin
    return enough & (sizes.magnitude <= float(law.fit_faint_magnitude))


def _conditional_cross_entropy(sizes: SizeHistograms, law: ConditionalRadiusLaw) -> float:
    """Mean negative log probability of a fitted galaxy's radius bin, with the weights of the fit."""
    rows = _fitted_rows(sizes, law)
    expected = sizes.expected_radii[rows]
    by_magnitude = np.sum(expected, axis=1)
    effective = expected * (np.minimum(by_magnitude, law.fit_effective_weight_cap) / by_magnitude)[:, None]
    probability = law.bin_probability(sizes.magnitude, sizes.log_radius_edges)[rows]
    return float(-np.sum(effective * np.log(np.maximum(probability, 1e-300))) / np.sum(effective))


def _marginal_total_variation(survey: GalaxySurvey, modeled_density: np.ndarray) -> float:
    """Half the summed difference between the observed and the modeled shares per radius bin."""
    width = np.diff(survey.sizes.log_radius_edges)
    observed = _observed_radius_density(survey) * width
    observed /= np.sum(observed)
    modeled = modeled_density * width
    modeled /= np.sum(modeled)
    return float(0.5 * np.sum(np.abs(modeled - observed)))


def _q1_fraction_beyond_fit(sizes: SizeHistograms, law: ConditionalRadiusLaw) -> float:
    by_magnitude = np.sum(sizes.expected_radii, axis=1)
    fainter = sizes.magnitude > law.fit_faint_magnitude
    return float(np.sum(by_magnitude[fainter]) / np.sum(by_magnitude))


def _generation_diagnostics(fit: GalaxyFit) -> dict[str, float]:
    """Densities of large galaxies in the generated population, and its share beyond the fitted magnitudes."""
    law, radius_law = fit.magnitude_law, fit.radius_law
    edges = _magnitudes(law, 6001, law.break_magnitude, float(radius_law.fit_faint_magnitude))
    magnitude = 0.5 * (edges[:-1] + edges[1:])
    mass = law.density(magnitude) * np.diff(edges)

    def density_above(radius_arcsec: float) -> float:
        bins = np.asarray(
            [radius_law.log_radius_min, float(np.log10(radius_arcsec)), radius_law.log_radius_max],
            dtype=np.float64)
        return float(np.sum(mass * radius_law.bin_probability(magnitude, bins)[:, 1]))

    def fraction(selected: np.ndarray) -> float:
        return float(np.sum(mass[selected]) / np.sum(mass))

    return {
        **{
            f"generation_density_re_ge_{radius}_arcsec": density_above(float(radius))
            for radius in (1, 2, 5, 8)
        },
        "generation_fraction_fainter_than_radius_fit": fraction(
            magnitude > float(radius_law.fit_faint_magnitude)),
        "generation_fraction_fainter_than_vis_25": fraction(magnitude >= 25.0),
    }
