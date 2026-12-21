"""The lognormal relation of physical size with luminosity and redshift, fitted to COSMOS."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from euclid_polish_lab.population.joint_galaxy.cosmology import COSMOLOGY
from euclid_polish_lab.population.joint_galaxy.grids import (
    COSMOS_FIT_MAG_MAX,
    COSMOS_FIT_MAG_MIN,
    COSMOS_FIT_Z_MAX,
    COSMOS_FIT_Z_MIN,
)
from euclid_polish_lab.population.joint_galaxy.results import SizeEvolutionFit


def fit_size_evolution(
    magnitude: np.ndarray,
    redshift: np.ndarray,
    radius_arcsec: np.ndarray,
) -> SizeEvolutionFit:
    """Fit the lognormal physical-size relation with deterministic clipping."""
    valid = (
        np.isfinite(magnitude) & np.isfinite(redshift)
        & np.isfinite(radius_arcsec) & (radius_arcsec > 0.0)
        & (magnitude >= COSMOS_FIT_MAG_MIN)
        & (magnitude < COSMOS_FIT_MAG_MAX)
        & (redshift >= COSMOS_FIT_Z_MIN) & (redshift < COSMOS_FIT_Z_MAX)
    )
    magnitude = magnitude[valid]
    redshift = redshift[valid]
    radius_arcsec = radius_arcsec[valid]
    distance_modulus = COSMOLOGY.distmod(redshift).value
    absolute_like = magnitude - distance_modulus
    kpc_per_arcsec = COSMOLOGY.kpc_proper_per_arcmin(redshift).value / 60.0
    log_radius = np.log10(radius_arcsec * kpc_per_arcsec)
    magnitude_coordinate = absolute_like + 20.0
    redshift_coordinate = np.log10(1.0 + redshift)
    design = np.column_stack((
        np.ones(len(magnitude)), magnitude_coordinate,
        redshift_coordinate, magnitude_coordinate**2,
        magnitude_coordinate * redshift_coordinate,
    ))
    keep = np.ones(len(magnitude), dtype=bool)
    for _ in range(4):
        coefficients, *_ = np.linalg.lstsq(
            design[keep], log_radius[keep], rcond=None,
        )
        residual = log_radius - design @ coefficients
        center = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - center)))
        robust_sigma = max(1.4826 * mad, 0.03)
        keep = np.abs(residual - center) <= 4.5 * robust_sigma
    coefficients, *_ = np.linalg.lstsq(design[keep], log_radius[keep], rcond=None)
    residual = log_radius[keep] - design[keep] @ coefficients
    initial_scatter = max(float(np.sqrt(np.mean(residual * residual))), 0.03)
    x_fit = magnitude_coordinate[keep]
    design_fit = design[keep]
    radius_fit = log_radius[keep]

    def objective(parameters: np.ndarray) -> float:
        mean = design_fit @ parameters[:5]
        log_scatter = np.clip(
            parameters[5] + parameters[6] * x_fit, -4.0, 1.0,
        )
        scatter = np.exp(log_scatter)
        standardized = (radius_fit - mean) / scatter
        return float(np.sum(log_scatter + 0.5 * standardized**2))

    initial = np.asarray([
        *coefficients, math.log(initial_scatter), 0.0,
    ])
    result = minimize(
        objective, initial, method="L-BFGS-B",
        bounds=(
            (-3.0, 3.0), (-1.0, 1.0), (-6.0, 6.0),
            (-0.20, 0.20), (-1.0, 1.0),
            (math.log(0.02), math.log(1.0)), (-0.20, 0.20),
        ),
        options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(f"size-distribution fit failed: {result.message}")
    coefficients = np.asarray(result.x[:5], dtype=np.float64)
    scatter = float(math.exp(result.x[5]))
    residual = radius_fit - design_fit @ coefficients
    residual_rms = float(np.sqrt(np.mean(residual**2)))
    fitted_scatter = np.exp(np.clip(
        result.x[5] + result.x[6] * x_fit, -4.0, 1.0,
    ))
    weighted_design = design_fit / fitted_scatter[:, None]
    mean_covariance = np.linalg.pinv(weighted_design.T @ weighted_design)
    scatter_design = np.column_stack((np.ones(len(x_fit)), x_fit))
    scatter_covariance = np.linalg.pinv(
        2.0 * scatter_design.T @ scatter_design,
    )
    errors = np.concatenate((
        np.sqrt(np.maximum(np.diag(mean_covariance), 0.0)),
        np.asarray([
            scatter * math.sqrt(max(scatter_covariance[0, 0], 0.0)),
            math.sqrt(max(scatter_covariance[1, 1], 0.0)),
        ]),
    ))
    return SizeEvolutionFit(
        log10_r0_kpc=float(coefficients[0]),
        magnitude_slope=float(coefficients[1]),
        log1pz_slope=float(coefficients[2]),
        magnitude_curvature=float(coefficients[3]),
        magnitude_redshift_interaction=float(coefficients[4]),
        scatter_dex=scatter,
        scatter_magnitude_slope=float(result.x[6]),
        residual_rms_dex=residual_rms,
        fitted_rows=int(np.sum(keep)),
        clipped_rows=int(len(keep) - np.sum(keep)),
        standard_errors=tuple(float(value) for value in errors),
    )
