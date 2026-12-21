"""Curves of a stellar fit, and the check that it reproduces the measured colors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish.sky.generation.stellar_sed import (
    EmpiricalStellarPrior,
    StarColorModel,
    deconvolved_draw,
)
from euclid_polish_lab.population.calibration.star_counts_fit import GaiaCounts
from euclid_polish_lab.population.calibration.star_sample import StarColorSample, renoised_colors
from euclid_polish_lab.population.calibration.weighted_statistics import COLOR_NAMES, WeightedColors

_POSTERIOR_SEED = 71591
_MODEL_SEED = 71033
_MODEL_DRAWS = 10_000
_HISTOGRAM_EDGES = 25
#: The largest difference of the medians and the range of width ratios of a valid fit.
_MEDIAN_ERROR_MAX_MAG = 0.08
_WIDTH_RATIO_RANGE = (0.80, 1.25)


@dataclass(frozen=True)
class StarFit:
    """The fitted count law and color model, with the data they were fitted to."""

    magnitude_law: StraightMagnitudeLaw
    count_diagnostics: dict[str, Any]
    colors: StarColorSample
    color_model: dict[str, Any]
    q1_counts: dict[str, Any]
    gaia: GaiaCounts


def fit_report(fit: StarFit, population: dict[str, Any]) -> dict[str, Any]:
    """The ``diagnostics``, ``posterior_predictive`` and ``quality_gates`` sections of the artifact.

    ``population`` is the section of the artifact that the magnitudes are sampled from.
    """
    measured = WeightedColors(fit.colors.color, fit.colors.weight)
    latent, predictive = _posterior_colors(fit)
    modeled = _modeled_colors({"population": population, "color_model": fit.color_model})
    quality = {
        color: _color_quality(color, latent.summary(), measured.summary(), predictive.summary())
        for color in COLOR_NAMES
    }
    narrowest, widest = _WIDTH_RATIO_RANGE
    return {
        "diagnostics": {
            "stellar_density_by_magnitude": _density_by_magnitude(fit),
            "parameters": {
                color: _color_panel(color, modeled[:, index], latent, measured, predictive)
                for index, color in enumerate(COLOR_NAMES)
            },
        },
        "posterior_predictive": {
            "colors": quality,
            "low_snr_rows_rejected": fit.colors.rejected["low_snr"],
        },
        "quality_gates": {
            "global_median_error_max_mag": _MEDIAN_ERROR_MAX_MAG,
            "robust_width_ratio_range": list(_WIDTH_RATIO_RANGE),
            "passed": all(
                color["posterior_predictive_median_error_mag"] <= _MEDIAN_ERROR_MAX_MAG
                and narrowest <= color["posterior_predictive_width_ratio"] <= widest
                for color in quality.values()
            ),
        },
    }


def _posterior_colors(fit: StarFit) -> tuple[WeightedColors, WeightedColors]:
    """One draw of the true colors of every measured star, and the same draw measured again.

    The draws use the deconvolution of the generator and the second set has the star's own flux errors, so it
    must reproduce the measured colors. A draw that is not detected in every band is missing in it.
    """
    sample, model = fit.colors, StarColorModel.from_payload(fit.color_model)
    rng = np.random.default_rng(_POSTERIOR_SEED)
    latent, measured_again, weights = [], [], []
    for index in range(sample.count):
        moments = model.bin_moments[model.serving_bin(float(sample.magnitude[index]))]
        if moments is None:
            raise ValueError("stellar colour model points at an empty bin")
        colors = deconvolved_draw(
            *moments, sample.color[index], model.noise_covariance[index], rng)
        latent.append(colors)
        noisy = renoised_colors(colors, sample.fluxes[index], rng)
        if noisy is not None:
            measured_again.append(noisy)
            weights.append(float(sample.weight[index]))
    return (
        WeightedColors(np.asarray(latent), sample.weight),
        WeightedColors(np.asarray(measured_again), np.asarray(weights)),
    )


def _modeled_colors(payload: dict[str, Any]) -> np.ndarray:
    """Colors of stars that the generator would draw, one column per color."""
    prior = EmpiricalStellarPrior.from_payload(payload)
    rng = np.random.default_rng(_MODEL_SEED)
    draws = [prior.sample(rng, prior.sample_magnitude(rng)).magnitudes for _ in range(_MODEL_DRAWS)]
    return np.asarray([
        [star["VIS"] - star["Y_E"], star["Y_E"] - star["J_E"], star["J_E"] - star["H_E"]]
        for star in draws
    ])


def _density_by_magnitude(fit: StarFit) -> dict[str, Any]:
    counts, law, gaia = fit.q1_counts, fit.magnitude_law, fit.gaia
    edges = np.asarray(counts["edges"], dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    expected = np.asarray([float(item["expected_stars"]) for item in counts["bins"]], dtype=np.float64)
    return {
        "x": centers.tolist(),
        "observed": (expected / float(counts["footprint_area_arcmin2"]) / np.diff(edges)).tolist(),
        "fitted": law.density(centers).tolist(),
        "gaia_x": gaia.magnitude.tolist(),
        "gaia_observed": gaia.density.tolist(),
        "gaia_fitted": gaia.line(fit.count_diagnostics["gaia"]),
        "fit_ranges": {
            survey: [region["fit_bright"], region["fit_faint"]] if region else None
            for survey, region in fit.count_diagnostics.items()
        },
        "sampling_interval": [law.mag_bright, law.mag_faint],
        "label": "Q1 PHZ probability-weighted stellar density",
        "unit": "stars / arcmin² / mag",
        "x_label": "native survey magnitude [AB]",
    }


def _color_panel(
    color: str, modeled: np.ndarray, latent: WeightedColors, measured: WeightedColors,
    predictive: WeightedColors,
) -> dict[str, Any]:
    """Histograms and statistics of one color: estimated true, measured, measured again and modeled."""
    true_colors = latent.colors[:, COLOR_NAMES.index(color)]
    edges = np.linspace(
        min(float(np.percentile(values, 1)) for values in (modeled, true_colors)),
        max(float(np.percentile(values, 99)) for values in (modeled, true_colors)),
        _HISTOGRAM_EDGES,
    )
    modeled_counts, _ = np.histogram(modeled, bins=edges)
    latent_summary, measured_summary = latent.summary(), measured.summary()
    return {
        "x": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "label": color.replace("_", " "),
        "unit": "AB mag",
        "density_unit": "probability density",
        "observed": latent.probability_density(color, edges),
        "observed_count": int(latent.weights.size),
        "weighted_count": float(np.sum(latent.weights)),
        "observed_label": "Estimated true colours of observed stars",
        "fitted": (modeled_counts / modeled.size / np.diff(edges)).tolist(),
        "fitted_count": int(modeled.size),
        "dirty_observed": measured.probability_density(color, edges),
        "dirty_observed_label": "Raw Euclid catalogue colours",
        "posterior_predictive": predictive.probability_density(color, edges),
        "posterior_predictive_label": "Estimated colours with simulated Euclid noise",
        "statistics": _panel_statistics(latent_summary, color),
        "dirty_statistics": _panel_statistics(measured_summary, color),
        "posterior_predictive_statistics": predictive.summary(),
        "summary": latent_summary,
        "dirty_summary": measured_summary,
    }


def _panel_statistics(summary: dict[str, Any], color: str) -> dict[str, float]:
    return {
        **summary[color],
        "expected_count": summary["effective_weight"],
        "effective_n": summary["effective_n"],
    }


def _color_quality(
    color: str, latent: dict[str, Any], measured: dict[str, Any], predictive: dict[str, Any],
) -> dict[str, Any]:
    """How well the colors measured again match the measured ones; infinite errors when there are none."""
    again = predictive.get(color)
    median_error = width_ratio = float("inf")
    if again:
        median_error = abs(again["p50"] - measured[color]["p50"])
        measured_width = measured[color]["p84"] - measured[color]["p16"]
        if measured_width > 0:
            width_ratio = (again["p84"] - again["p16"]) / measured_width
    return {
        "posterior_predictive_median_error_mag": median_error,
        "posterior_predictive_width_ratio": width_ratio,
        "intrinsic_summary": latent[color],
        "measured_summary": measured[color],
        "posterior_predictive_summary": again or {},
    }
