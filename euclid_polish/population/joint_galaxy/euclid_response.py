"""How Euclid sees the latent population: photometry, measured size and completeness."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from euclid_polish.photometry import ab_mag_to_uJy
from euclid_polish.population.joint_galaxy.count_statistics import (
    finite_covariance_errors,
    signed_poisson_residual,
)
from euclid_polish.population.joint_galaxy.grids import (
    BRIGHT_TRANSFER_MAG_MAX,
    EUCLID_LOG_RE_EDGES,
    EUCLID_MAG_EDGES,
)
from euclid_polish.population.joint_galaxy.results import EuclidResponseFit


def _unpack_response(parameters: np.ndarray) -> tuple[float, ...]:
    return (
        float(np.exp(parameters[0])),
        float(parameters[1]),
        float(np.exp(parameters[2])),
        float(np.exp(parameters[3])),
        float(np.exp(parameters[4])),
        float(np.exp(parameters[5])),
        float(parameters[6]),
        float(np.exp(parameters[7])),
        float(np.exp(parameters[8])),
    )


def euclid_flux_error_model(
    euclid: dict[str, np.ndarray | int | float | str],
) -> float:
    """Return the robust galaxy-weighted VIS aperture-flux error in microJy.

    MER aperture-flux errors are approximately homoscedastic in flux space.
    Their weighted median is therefore used directly in the likelihood instead
    of applying a faint-source delta-method conversion to magnitude error.
    """
    error = np.asarray(euclid["flux_error_uJy"], dtype=np.float64)
    weight = np.asarray(euclid["weight"], dtype=np.float64)
    valid = (
        np.isfinite(error) & (error > 0.0)
        & np.isfinite(weight) & (weight > 0.0)
    )
    if int(np.sum(valid)) < 100:
        raise ValueError("Euclid catalogue has insufficient VIS flux-error rows")
    values = error[valid]
    weights = weight[valid]
    order = np.argsort(values)
    values = values[order]
    cumulative = np.cumsum(weights[order])
    result = float(np.interp(0.5 * cumulative[-1], cumulative, values))
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError("Euclid VIS flux-error estimate is invalid")
    return result


def _flux_space_magnitude_probability(
    mean_magnitude: np.ndarray,
    intrinsic_scatter_mag: float,
    magnitude_edges: np.ndarray,
    measurement_flux_error_uJy: float,
) -> np.ndarray:
    """Probability of observed magnitude bins after Gaussian flux noise."""
    if not np.isfinite(measurement_flux_error_uJy) or measurement_flux_error_uJy <= 0:
        raise ValueError("Euclid VIS flux error must be positive")
    nodes, weights = np.polynomial.hermite.hermgauss(9)
    intrinsic_magnitude = (
        np.asarray(mean_magnitude, dtype=np.float64)[:, None]
        + math.sqrt(2.0) * intrinsic_scatter_mag * nodes[None, :]
    )
    true_flux = np.asarray(ab_mag_to_uJy(intrinsic_magnitude))
    upper_flux = np.asarray(ab_mag_to_uJy(magnitude_edges[:-1]))
    lower_flux = np.asarray(ab_mag_to_uJy(magnitude_edges[1:]))
    probability = ndtr(
        (upper_flux[None, None, :] - true_flux[:, :, None])
        / measurement_flux_error_uJy
    ) - ndtr(
        (lower_flux[None, None, :] - true_flux[:, :, None])
        / measurement_flux_error_uJy
    )
    return np.sum(
        probability * (weights / math.sqrt(math.pi))[None, :, None], axis=1,
    )


def predict_euclid_histogram(
    latent_magnitude_radius_density: np.ndarray,
    latent_magnitude: np.ndarray,
    latent_log_radius: np.ndarray,
    parameters: np.ndarray,
    *,
    magnitude_edges: np.ndarray = EUCLID_MAG_EDGES,
    log_radius_edges: np.ndarray = EUCLID_LOG_RE_EDGES,
    measurement_flux_error_uJy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pass the latent population through the fitted Euclid response."""
    (
        population_scale, offset, slope, intrinsic_scatter, size_scale, size_floor,
        m50, width, surface_brightness_penalty,
    ) = _unpack_response(parameters)
    latent_m, latent_log_r = np.meshgrid(
        latent_magnitude, latent_log_radius, indexing="ij",
    )
    weights = np.asarray(latent_magnitude_radius_density, dtype=np.float64).ravel()
    source_magnitude = latent_m.ravel()
    source_radius = np.power(10.0, latent_log_r.ravel())
    mean_vis = 24.0 + slope * (source_magnitude - 24.0) + offset
    observed_radius = np.sqrt(
        np.square(size_scale * source_radius) + size_floor**2
    )
    observed_log_radius = np.log10(observed_radius)
    radius_index = np.searchsorted(
        log_radius_edges, observed_log_radius, side="right",
    ) - 1
    magnitude_centers = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    magnitude_probability = _flux_space_magnitude_probability(
        mean_vis, intrinsic_scatter, magnitude_edges,
        measurement_flux_error_uJy,
    )
    mean_surface_brightness = (
        magnitude_centers[None, :]
        + 2.5 * np.log10(2.0 * np.pi * observed_radius[:, None] ** 2)
    )
    logit = (
        (m50 - magnitude_centers[None, :]) / width
        - surface_brightness_penalty * (mean_surface_brightness - 24.0)
    )
    completeness = 1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0)))
    contribution = (
        population_scale * weights[:, None]
        * magnitude_probability * completeness
    )
    predicted = np.zeros(
        (len(magnitude_edges) - 1, len(log_radius_edges) - 1),
        dtype=np.float64,
    )
    for index in range(predicted.shape[1]):
        selected = radius_index == index
        if np.any(selected):
            predicted[:, index] = np.sum(contribution[selected], axis=0)
    return predicted, completeness


def fit_euclid_response(
    latent_cube: dict[str, np.ndarray],
    euclid: dict[str, np.ndarray | int | float | str],
    *,
    area_arcmin2: float,
    unresolved_policy: str = "keep",
    unresolved_radius_arcsec: float = 0.10,
    log_radius_edges: np.ndarray = EUCLID_LOG_RE_EDGES,
    measurement_flux_error_uJy: float | None = None,
    bright_transfer_magnitude_max: float = BRIGHT_TRANSFER_MAG_MAX,
) -> tuple[EuclidResponseFit, np.ndarray, np.ndarray]:
    """Fit a frozen bright transfer, then Euclid size and completeness.

    The normalization and affine F814W-to-VIS relation are determined only
    from the high-S/N magnitude counts brighter than
    ``bright_transfer_magnitude_max``.  Those four parameters are frozen while
    the full magnitude-size plane determines the size proxy and faint
    completeness response.
    """
    if area_arcmin2 <= 0.0:
        raise ValueError("Euclid area must be positive")
    if unresolved_policy not in {"keep", "drop", "censor"}:
        raise ValueError(f"unsupported unresolved policy: {unresolved_policy}")
    radius_edges = np.asarray(log_radius_edges, dtype=np.float64)
    threshold = math.log10(unresolved_radius_arcsec)
    if unresolved_policy != "keep" and not np.any(
        np.isclose(radius_edges, threshold, atol=1e-10, rtol=0.0)
    ):
        raise ValueError("unresolved radius must be an explicit histogram edge")
    unresolved_bins = radius_edges[1:] <= threshold + 1e-10
    resolved_bins = radius_edges[:-1] >= threshold - 1e-10
    magnitude = np.asarray(euclid["magnitude"], dtype=np.float64)
    radius = np.asarray(euclid["radius_arcsec"], dtype=np.float64)
    weight = np.asarray(euclid["weight"], dtype=np.float64)
    observed, _, _ = np.histogram2d(
        magnitude, np.log10(radius),
        bins=(EUCLID_MAG_EDGES, radius_edges),
        weights=weight,
    )
    latent_magnitude_radius = np.sum(
        np.asarray(latent_cube["density"], dtype=np.float64), axis=0,
    )
    flux_error = (
        euclid_flux_error_model(euclid)
        if measurement_flux_error_uJy is None
        else float(measurement_flux_error_uJy)
    )
    if not np.isfinite(flux_error) or flux_error <= 0.0:
        raise ValueError("explicit Euclid VIS flux error is invalid")

    magnitude_centers = 0.5 * (EUCLID_MAG_EDGES[:-1] + EUCLID_MAG_EDGES[1:])
    bright_bins = magnitude_centers < bright_transfer_magnitude_max
    if int(np.sum(bright_bins)) < 8:
        raise ValueError("bright transfer window contains too few magnitude bins")
    observed_magnitude, _ = np.histogram(
        magnitude, bins=EUCLID_MAG_EDGES, weights=weight,
    )
    latent_magnitude_density = np.sum(latent_magnitude_radius, axis=1)

    def bright_prediction(parameters: np.ndarray) -> np.ndarray:
        scale = float(np.exp(parameters[0]))
        offset = float(parameters[1])
        slope = float(np.exp(parameters[2]))
        scatter = float(np.exp(parameters[3]))
        mean_vis = (
            24.0 + slope * (
                np.asarray(latent_cube["magnitude"], dtype=np.float64) - 24.0
            ) + offset
        )
        probability = _flux_space_magnitude_probability(
            mean_vis, scatter, EUCLID_MAG_EDGES, flux_error,
        )
        return scale * latent_magnitude_density @ probability

    def bright_data_residual(parameters: np.ndarray) -> np.ndarray:
        predicted = bright_prediction(parameters) * area_arcmin2
        return signed_poisson_residual(
            observed_magnitude[bright_bins], predicted[bright_bins],
        )

    def bright_residual(parameters: np.ndarray) -> np.ndarray:
        priors = np.asarray([
            parameters[0] / 0.35,
            parameters[1] / 0.70,
            parameters[2] / 0.25,
            (parameters[3] - math.log(0.25)) / 0.8,
        ])
        return np.concatenate((bright_data_residual(parameters), priors))

    bright_initial = np.asarray([0.0, 0.0, 0.0, math.log(0.25)])
    bright_lower = np.asarray([
        math.log(0.2), -1.5, math.log(0.5), math.log(0.02),
    ])
    bright_upper = np.asarray([
        math.log(5.0), 1.5, math.log(1.5), math.log(1.20),
    ])
    bright_result = least_squares(
        bright_residual, bright_initial,
        bounds=(bright_lower, bright_upper), max_nfev=800,
        xtol=2e-9, ftol=2e-9, gtol=2e-9,
    )
    frozen_transfer = np.asarray(bright_result.x, dtype=np.float64)

    def response_parameters(parameters: np.ndarray) -> np.ndarray:
        return np.concatenate((frozen_transfer, parameters))

    def data_residual(response_only_parameters: np.ndarray) -> np.ndarray:
        parameters = response_parameters(response_only_parameters)
        predicted_density, _ = predict_euclid_histogram(
            latent_magnitude_radius,
            np.asarray(latent_cube["magnitude"]),
            np.asarray(latent_cube["log_radius"]),
            parameters,
            log_radius_edges=radius_edges,
            measurement_flux_error_uJy=flux_error,
        )
        predicted = predicted_density * area_arcmin2
        if unresolved_policy == "keep":
            return signed_poisson_residual(observed, predicted).ravel()
        resolved = signed_poisson_residual(
            observed[:, resolved_bins], predicted[:, resolved_bins],
        ).ravel()
        if unresolved_policy == "drop":
            return resolved
        unresolved = signed_poisson_residual(
            np.sum(observed[:, unresolved_bins], axis=1),
            np.sum(predicted[:, unresolved_bins], axis=1),
        ).ravel()
        return np.concatenate((resolved, unresolved))

    def residual(response_only_parameters: np.ndarray) -> np.ndarray:
        catalogue_residual = data_residual(response_only_parameters)
        priors = np.asarray([
            response_only_parameters[0] / 0.60,
            (response_only_parameters[1] - math.log(0.09)) / 0.55,
            (response_only_parameters[2] - 25.2) / 1.4,
            (response_only_parameters[3] - math.log(0.40)) / 0.8,
            (response_only_parameters[4] - math.log(0.20)) / 1.2,
        ])
        return np.concatenate((catalogue_residual, priors))

    initial = np.asarray([
        0.0, math.log(0.09), 25.2, math.log(0.40), math.log(0.20),
    ])
    lower = np.asarray([
        math.log(0.2), math.log(0.02), 22.0, math.log(0.04), math.log(0.005),
    ])
    upper = np.asarray([
        math.log(5.0), math.log(0.35), 28.5, math.log(2.0), math.log(5.0),
    ])
    result = least_squares(
        residual, initial, bounds=(lower, upper), max_nfev=1200,
        xtol=2e-9, ftol=2e-9, gtol=2e-9,
    )
    all_parameters = response_parameters(result.x)
    predicted_density, _ = predict_euclid_histogram(
        latent_magnitude_radius,
        np.asarray(latent_cube["magnitude"]),
        np.asarray(latent_cube["log_radius"]),
        all_parameters,
        log_radius_edges=radius_edges,
        measurement_flux_error_uJy=flux_error,
    )
    final_data_residual = data_residual(result.x)
    deviance = float(np.sum(final_data_residual**2))
    dof = max(1, final_data_residual.size - len(all_parameters))
    values = _unpack_response(all_parameters)
    bright_data = bright_data_residual(bright_result.x)
    bright_deviance = float(np.sum(bright_data**2))
    bright_dof = max(1, bright_data.size - len(bright_result.x))
    bright_errors = np.asarray(
        finite_covariance_errors(bright_result, bright_dof), dtype=np.float64,
    )
    response_errors = np.asarray(
        finite_covariance_errors(result, dof), dtype=np.float64,
    )
    transformed_errors = np.concatenate((bright_errors, response_errors))
    for index in (0, 2, 3, 4, 5, 7, 8):
        transformed_errors[index] *= values[index]
    fit = EuclidResponseFit(
        population_scale=values[0],
        vis_minus_f814w_mag=values[1],
        magnitude_slope=values[2],
        scatter_mag=values[3],
        measurement_flux_error_uJy=flux_error,
        size_scale=values[4],
        size_floor_arcsec=values[5],
        completeness_m50=values[6],
        completeness_width_mag=values[7],
        surface_brightness_penalty=values[8],
        bright_transfer_magnitude_max=float(bright_transfer_magnitude_max),
        bright_poisson_deviance=bright_deviance,
        bright_dof=bright_dof,
        poisson_deviance=deviance,
        dof=dof,
        standard_errors=tuple(float(value) for value in transformed_errors),
    )
    return fit, observed, predicted_density
