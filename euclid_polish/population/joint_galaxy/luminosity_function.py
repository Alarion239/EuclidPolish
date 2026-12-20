"""The evolving Schechter luminosity function, fitted to the COSMOS counts."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from euclid_polish.population.joint_galaxy.cosmology import COSMOLOGY
from euclid_polish.population.joint_galaxy.count_statistics import (
    finite_covariance_errors,
    fit_fractional_overdispersion,
    signed_negative_binomial_residual,
    signed_poisson_residual,
)
from euclid_polish.population.joint_galaxy.grids import (
    COSMOS_AREA_ARCMIN2,
    COSMOS_FIT_MAG_MAX,
    COSMOS_FIT_MAG_MIN,
    COSMOS_FIT_Z_MAX,
    COSMOS_FIT_Z_MIN,
    LF_MAG_EDGES,
    LF_Z_EDGES,
)
from euclid_polish.population.joint_galaxy.results import SchechterEvolutionFit


def _lf_expected_counts(
    parameters: np.ndarray,
    *,
    z_edges: np.ndarray = LF_Z_EDGES,
    magnitude_edges: np.ndarray = LF_MAG_EDGES,
    area_arcmin2: float = COSMOS_AREA_ARCMIN2,
) -> np.ndarray:
    (
        log_phi, m_star_0, alpha_0, q_evolution, p_evolution,
        alpha_evolution, q_quadratic, p_quadratic,
    ) = parameters
    z = 0.5 * (z_edges[:-1] + z_edges[1:])
    magnitude = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    zz, mm = np.meshgrid(z, magnitude, indexing="ij")
    log1pz = np.log10(1.0 + zz)
    m_star = (
        m_star_0 + q_evolution * log1pz
        + q_quadratic * log1pz**2
    )
    alpha = alpha_0 + alpha_evolution * log1pz
    absolute_like = mm - COSMOLOGY.distmod(z).value[:, None]
    ratio = np.power(
        10.0, np.clip(0.4 * (m_star - absolute_like), -20.0, 20.0)
    )
    phi_star = np.exp(log_phi) * np.power(
        1.0 + zz, p_evolution + p_quadratic * log1pz,
    )
    density = (
        0.4 * np.log(10.0) * phi_star
        * np.power(ratio, alpha + 1.0) * np.exp(-ratio)
    )
    steradian_to_arcmin2 = ((180.0 / np.pi) * 60.0) ** 2
    volume = (
        COSMOLOGY.differential_comoving_volume(z).value
        / steradian_to_arcmin2
    )[:, None]
    return (
        area_arcmin2 * volume * np.diff(z_edges)[:, None]
        * np.diff(magnitude_edges)[None, :] * density
    )


def fit_schechter_evolution(
    magnitude: np.ndarray,
    redshift: np.ndarray,
    *,
    area_arcmin2: float = COSMOS_AREA_ARCMIN2,
) -> tuple[SchechterEvolutionFit, np.ndarray, np.ndarray]:
    """Fit an evolving Schechter intensity to the complete COSMOS window."""
    selected = (
        np.isfinite(magnitude) & np.isfinite(redshift)
        & (magnitude >= COSMOS_FIT_MAG_MIN)
        & (magnitude < COSMOS_FIT_MAG_MAX)
        & (redshift >= COSMOS_FIT_Z_MIN) & (redshift < COSMOS_FIT_Z_MAX)
    )
    observed, _, _ = np.histogram2d(
        redshift[selected], magnitude[selected],
        bins=(LF_Z_EDGES, LF_MAG_EDGES),
    )

    def poisson_residual(parameters: np.ndarray) -> np.ndarray:
        predicted = _lf_expected_counts(
            parameters, area_arcmin2=area_arcmin2,
        )
        return signed_poisson_residual(observed, predicted).ravel()

    initial = np.asarray([
        math.log(0.003), -22.0, -1.4, -0.7, -0.5, 0.0, 0.0, 0.0,
    ])
    lower = np.asarray([
        math.log(1e-8), -30.0, -2.4, -15.0, -10.0, -1.5, -15.0, -15.0,
    ])
    upper = np.asarray([
        math.log(1.0), -10.0, -0.30, 15.0, 10.0, 1.5, 15.0, 15.0,
    ])
    result = least_squares(
        poisson_residual, initial, bounds=(lower, upper),
        max_nfev=2000,
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
    )
    predicted = _lf_expected_counts(result.x, area_arcmin2=area_arcmin2)
    fractional_scatter = fit_fractional_overdispersion(observed, predicted)
    deviance = float(np.sum(signed_poisson_residual(observed, predicted) ** 2))
    nb_deviance = float(np.sum(signed_negative_binomial_residual(
        observed, predicted, fractional_scatter,
    ) ** 2))
    dof = max(1, observed.size - len(result.x))
    fit = SchechterEvolutionFit(
        log_phi_star=float(result.x[0]),
        m_star_0=float(result.x[1]),
        alpha=float(result.x[2]),
        m_star_log1pz_slope=float(result.x[3]),
        log_phi_log1pz_slope=float(result.x[4]),
        alpha_log1pz_slope=float(result.x[5]),
        m_star_log1pz_quadratic=float(result.x[6]),
        log_phi_log1pz_quadratic=float(result.x[7]),
        cosmic_variance_fractional_scatter=fractional_scatter,
        poisson_deviance=deviance,
        negative_binomial_deviance=nb_deviance,
        dof=dof,
        standard_errors=finite_covariance_errors(result, dof),
    )
    return fit, observed, predicted


def schechter_density(
    fit: SchechterEvolutionFit, z: np.ndarray, magnitude: np.ndarray,
) -> np.ndarray:
    zz, mm = np.meshgrid(z, magnitude, indexing="ij")
    log1pz = np.log10(1.0 + zz)
    m_star = (
        fit.m_star_0 + fit.m_star_log1pz_slope * log1pz
        + fit.m_star_log1pz_quadratic * log1pz**2
    )
    alpha = fit.alpha + fit.alpha_log1pz_slope * log1pz
    absolute_like = mm - COSMOLOGY.distmod(z).value[:, None]
    ratio = np.power(
        10.0, np.clip(0.4 * (m_star - absolute_like), -20.0, 20.0)
    )
    phi_star = np.exp(fit.log_phi_star) * np.power(
        1.0 + zz,
        fit.log_phi_log1pz_slope
        + fit.log_phi_log1pz_quadratic * log1pz,
    )
    return (
        0.4 * np.log(10.0) * phi_star
        * np.power(ratio, alpha + 1.0) * np.exp(-ratio)
    )
