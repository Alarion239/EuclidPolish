"""How well the Euclid response predicts cones that it was not fitted to."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from euclid_polish_lab.population.joint_galaxy.count_statistics import signed_poisson_residual
from euclid_polish_lab.population.joint_galaxy.euclid_response import (
    fit_euclid_response,
    predict_euclid_histogram,
)
from euclid_polish_lab.population.joint_galaxy.grids import (
    EUCLID_CENSORED_LOG_RE_EDGES,
    EUCLID_MAG_EDGES,
    EUCLID_UNRESOLVED_RADIUS_ARCSEC,
)
from euclid_polish_lab.population.joint_galaxy.results import EuclidResponseFit

_ROW_FIELDS = ("magnitude", "radius_arcsec", "magnitude_error", "flux_error_uJy", "weight", "cone_index")


def cross_validate_euclid_response(
    cube: dict[str, np.ndarray], euclid: dict[str, Any], area_arcmin2: float, *, folds: int = 4,
) -> dict[str, Any]:
    """Refit the response without every ``folds``-th cone and compare it with those cones.

    Parameters
    ----------
    cube : dict
        The latent population, which is the same in every fold.
    euclid : dict
        The sample of :func:`read_euclid_population`.
    area_arcmin2 : float
        Area of all cones, which have the same size.
    folds : int
        Number of cone groups.
    """
    cone_index = np.asarray(euclid["cone_index"], dtype=np.int64)
    cones = np.unique(cone_index)
    if cones.size < folds:
        raise ValueError("Euclid cross-validation needs at least four cones")
    results: list[dict[str, Any]] = []
    for fold in range(folds):
        test_cones = cones[fold::folds]
        is_test = np.isin(cone_index, test_cones)
        rows = {name: np.asarray(euclid[name]) for name in _ROW_FIELDS}
        test_area = area_arcmin2 * len(test_cones) / len(cones)
        response, _observed, _predicted = fit_euclid_response(
            cube, {name: values[~is_test] for name, values in rows.items()},
            area_arcmin2=area_arcmin2 - test_area,
            unresolved_policy="censor",
            unresolved_radius_arcsec=EUCLID_UNRESOLVED_RADIUS_ARCSEC,
            log_radius_edges=EUCLID_CENSORED_LOG_RE_EDGES,
        )
        results.append({
            "fold": fold + 1,
            "test_cones": [int(value) for value in test_cones],
            "test_area_arcmin2": test_area,
            **_agreement(
                cube, {name: values[is_test] for name, values in rows.items()}, response, test_area),
        })
    return {
        "folds": results,
        "mean_reduced_poisson_deviance": float(np.mean([
            item["reduced_poisson_deviance"] for item in results
        ])),
        "interpretation": (
            "Four cone-group folds; the Euclid response is refitted on the "
            "other cones and evaluated on unseen cones with exact radius bins "
            f"at or above {EUCLID_UNRESOLVED_RADIUS_ARCSEC:.2f} arcsec and one "
            "magnitude-conditioned left-censored bin below it. The cached "
            "cones share one query radius, so total area is apportioned equally."
        ),
    }


def _agreement(
    cube: dict[str, np.ndarray], held_out: dict[str, np.ndarray], response: EuclidResponseFit,
    area_arcmin2: float,
) -> dict[str, float]:
    """Deviance per bin and total density of the held-out galaxies and of the model."""
    edges = EUCLID_CENSORED_LOG_RE_EDGES
    observed, _, _ = np.histogram2d(
        held_out["magnitude"], np.log10(held_out["radius_arcsec"]),
        bins=(EUCLID_MAG_EDGES, edges), weights=held_out["weight"],
    )
    density, _ = predict_euclid_histogram(
        np.sum(np.asarray(cube["density"]), axis=0),
        np.asarray(cube["magnitude"]),
        np.asarray(cube["log_radius"]),
        _fitted_parameters(response),
        log_radius_edges=edges,
        measurement_flux_error_uJy=response.measurement_flux_error_uJy,
    )
    predicted = density * area_arcmin2
    unresolved = edges[1:] <= math.log10(EUCLID_UNRESOLVED_RADIUS_ARCSEC) + 1e-10
    exact = signed_poisson_residual(observed[:, ~unresolved], predicted[:, ~unresolved])
    censored = signed_poisson_residual(
        np.sum(observed[:, unresolved], axis=1), np.sum(predicted[:, unresolved], axis=1))
    deviance = float(np.sum(exact**2) + np.sum(censored**2))
    return {
        "reduced_poisson_deviance": deviance / (exact.size + censored.size),
        "observed_weighted_density_arcmin2": float(np.sum(observed)) / area_arcmin2,
        "predicted_density_arcmin2": float(np.sum(density)),
    }


def _fitted_parameters(response: EuclidResponseFit) -> np.ndarray:
    """The response as :func:`predict_euclid_histogram` takes it, with logarithms of the positive values."""
    return np.asarray([
        math.log(response.population_scale),
        response.vis_minus_f814w_mag,
        math.log(response.magnitude_slope),
        math.log(response.scatter_mag),
        math.log(response.size_scale),
        math.log(response.size_floor_arcsec),
        response.completeness_m50,
        math.log(response.completeness_width_mag),
        math.log(response.surface_brightness_penalty),
    ])
