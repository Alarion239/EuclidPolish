"""Correct the redshift distribution of the draw cube with the PHZ redshift PDFs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from euclid_polish_lab.population.joint_galaxy.count_statistics import poisson_deviance


def _phz_observed_plane(
    phz: dict[str, np.ndarray | int], magnitude_edges: np.ndarray,
    *, cone_mask: np.ndarray | None = None,
) -> np.ndarray:
    probability = np.asarray(phz["pdf_probability"], dtype=np.float64)
    magnitude = np.asarray(phz["magnitude"], dtype=np.float64)
    weight = np.asarray(phz["galaxy_probability"], dtype=np.float64)
    valid = (
        np.asarray(phz["has_pdf"], dtype=bool)
        & np.isfinite(magnitude) & (magnitude < 24.5)
        & np.isfinite(weight) & (weight >= 0.0) & (weight <= 1.0)
    )
    if cone_mask is not None:
        valid &= np.asarray(cone_mask, dtype=bool)
    result = np.zeros(
        (probability.shape[1], magnitude_edges.size - 1), dtype=np.float64,
    )
    magnitude_bin = np.searchsorted(
        magnitude_edges, magnitude, side="right",
    ) - 1
    for index in np.flatnonzero(valid):
        column = int(magnitude_bin[index])
        if 0 <= column < result.shape[1]:
            result[:, column] += weight[index] * probability[index]
    return result


def _rebin_probability_mass(
    probability: np.ndarray,
    source_edges: np.ndarray,
    target_edges: np.ndarray,
) -> np.ndarray:
    """Conservatively move binned PDF mass onto another grid.

    The compact PHZ cache uses the luminosity-function redshift grid, while
    the generation cube uses the finer latent grid.  Treat the probability
    density as uniform inside each cached bin and distribute its mass by bin
    overlap.  Both grids must cover the same redshift interval so no posterior
    mass is silently discarded or invented.
    """
    values = np.asarray(probability, dtype=np.float64)
    source = np.asarray(source_edges, dtype=np.float64)
    target = np.asarray(target_edges, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != source.size - 1:
        raise ValueError("PHZ probability matrix does not match its redshift grid")
    if (
        source.size < 2
        or target.size < 2
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
        or np.any(np.diff(source) <= 0.0)
        or np.any(np.diff(target) <= 0.0)
    ):
        raise ValueError("PHZ and analytical redshift grids must be finite and increasing")
    if not np.allclose(
        [source[0], source[-1]],
        [target[0], target[-1]],
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("PHZ and analytical redshift grids cover different ranges")

    overlap = np.maximum(
        0.0,
        np.minimum(source[1:, None], target[None, 1:])
        - np.maximum(source[:-1, None], target[None, :-1]),
    )
    transfer = overlap / np.diff(source)[:, None]
    rebinned = values @ transfer
    if not np.allclose(
        np.sum(rebinned, axis=1),
        np.sum(values, axis=1),
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("PHZ PDF rebinning did not conserve probability mass")
    return rebinned


def _scaled_plane_prediction(
    baseline: np.ndarray, observed: np.ndarray,
    correction: np.ndarray | None = None,
) -> np.ndarray:
    prediction = np.asarray(baseline, dtype=np.float64).copy()
    if correction is not None:
        prediction *= np.asarray(correction, dtype=np.float64)
    totals = np.sum(prediction, axis=0)
    observed_totals = np.sum(observed, axis=0)
    scale = np.divide(
        observed_totals, totals, out=np.zeros_like(totals), where=totals > 0.0,
    )
    return prediction * scale[None, :]


def _fit_plane_correction(
    baseline: np.ndarray, observed: np.ndarray, magnitude_edges: np.ndarray,
) -> np.ndarray:
    predicted = _scaled_plane_prediction(baseline, observed)
    ratio = (observed + 0.5) / (predicted + 0.5)
    correction = np.exp(gaussian_filter(np.log(ratio), sigma=(1.0, 1.0)))
    baseline_total = np.sum(baseline, axis=0)
    corrected_total = np.sum(baseline * correction, axis=0)
    correction *= np.divide(
        baseline_total, corrected_total,
        out=np.ones_like(baseline_total), where=corrected_total > 0.0,
    )[None, :]
    centers = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    taper = np.clip((24.5 - centers) / 0.5, 0.0, 1.0)
    correction = np.exp(
        np.log(np.maximum(correction, 1e-12)) * taper[None, :]
    )
    corrected_total = np.sum(baseline * correction, axis=0)
    correction *= np.divide(
        baseline_total, corrected_total,
        out=np.ones_like(baseline_total), where=corrected_total > 0.0,
    )[None, :]
    return correction


def fit_phz_redshift_correction(
    draw: dict[str, np.ndarray], phz: dict[str, np.ndarray | int],
) -> dict[str, Any]:
    """Fit and cross-validate a density-preserving PHZ redshift correction."""
    z_edges = np.asarray(draw["z_edges"], dtype=np.float64)
    magnitude_edges = np.asarray(draw["vis_magnitude_edges"], dtype=np.float64)
    pdf_edges = np.asarray(phz["pdf_z_edges"], dtype=np.float64)
    grids_match = z_edges.shape == pdf_edges.shape and np.allclose(
        z_edges, pdf_edges, rtol=0.0, atol=1e-10,
    )
    phz_for_fit = phz
    if not grids_match:
        phz_for_fit = {
            **phz,
            "pdf_probability": _rebin_probability_mass(
                np.asarray(phz["pdf_probability"], dtype=np.float64),
                pdf_edges,
                z_edges,
            ),
            "pdf_z_edges": z_edges,
        }
    baseline = np.sum(np.asarray(draw["density"], dtype=np.float64), axis=2)
    observed = _phz_observed_plane(phz_for_fit, magnitude_edges)
    correction = _fit_plane_correction(baseline, observed, magnitude_edges)
    corrected = _scaled_plane_prediction(baseline, observed, correction)
    baseline_prediction = _scaled_plane_prediction(baseline, observed)
    supported = observed >= 1.0
    fractional = np.abs(corrected - observed) / np.maximum(observed, 1.0)
    median_fractional = (
        float(np.median(fractional[supported])) if np.any(supported) else float("inf")
    )
    cone_index = np.asarray(phz_for_fit["cone_index"], dtype=np.int64)
    cones = np.unique(cone_index)
    folds: list[dict[str, Any]] = []
    for fold_cones in np.array_split(cones, 4) if cones.size >= 4 else []:
        test = np.isin(cone_index, fold_cones)
        train_observed = _phz_observed_plane(
            phz_for_fit, magnitude_edges, cone_mask=~test,
        )
        test_observed = _phz_observed_plane(
            phz_for_fit, magnitude_edges, cone_mask=test,
        )
        fold_correction = _fit_plane_correction(
            baseline, train_observed, magnitude_edges,
        )
        baseline_test = _scaled_plane_prediction(baseline, test_observed)
        corrected_test = _scaled_plane_prediction(
            baseline, test_observed, fold_correction,
        )
        baseline_deviance = poisson_deviance(test_observed, baseline_test)
        corrected_deviance = poisson_deviance(test_observed, corrected_test)
        folds.append({
            "test_cones": [int(value) for value in fold_cones],
            "baseline_deviance": baseline_deviance,
            "corrected_deviance": corrected_deviance,
            "improvement_fraction": (
                (baseline_deviance - corrected_deviance) / baseline_deviance
                if baseline_deviance > 0.0 else 0.0
            ),
        })
    mean_improvement = (
        float(np.mean([fold["improvement_fraction"] for fold in folds]))
        if folds else 0.0
    )
    corrected_density = baseline * correction
    density_change = float(
        abs(np.sum(corrected_density) - np.sum(baseline))
        / max(np.sum(baseline), 1e-12)
    )
    return {
        "version": 1,
        "z_edges": z_edges.tolist(),
        "input_pdf_z_edges": pdf_edges.tolist(),
        "pdf_rebinned": not grids_match,
        "vis_magnitude_edges": magnitude_edges.tolist(),
        "factor": correction.tolist(),
        "observed_weighted_counts": observed.tolist(),
        "baseline_weighted_counts": baseline_prediction.tolist(),
        "corrected_weighted_counts": corrected.tolist(),
        "baseline_deviance": poisson_deviance(observed, baseline_prediction),
        "corrected_deviance": poisson_deviance(observed, corrected),
        "median_absolute_fractional_residual": median_fractional,
        "density_change_fraction": density_change,
        "cross_validation": {
            "folds": folds,
            "mean_improvement_fraction": mean_improvement,
        },
    }
