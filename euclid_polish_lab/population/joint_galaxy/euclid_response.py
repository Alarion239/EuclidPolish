"""How Euclid sees the latent population: photometry, measured size and completeness."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from euclid_polish.photometry import ab_mag_to_uJy
from euclid_polish_lab.population.joint_galaxy.count_statistics import (
    finite_covariance_errors,
    signed_poisson_residual,
)
from euclid_polish_lab.population.joint_galaxy.grids import (
    BRIGHT_TRANSFER_MAG_MAX,
    EUCLID_LOG_RE_EDGES,
    EUCLID_MAG_EDGES,
)
from euclid_polish_lab.population.joint_galaxy.results import EuclidResponseFit

#: Magnitude at which the F814W-to-VIS relation has no slope term.
TRANSFER_PIVOT_MAG = 24.0
#: How sources below the resolution limit enter the fit: with their measured radius, not at all, or only
#: through their magnitude.
UNRESOLVED_POLICIES = ("keep", "drop", "censor")


class ResponseParameters(NamedTuple):
    """The physical values of the fitted response."""

    population_scale: float
    vis_minus_f814w_mag: float
    magnitude_slope: float
    scatter_mag: float
    size_scale: float
    size_floor_arcsec: float
    completeness_m50: float
    completeness_width_mag: float
    surface_brightness_penalty: float

    @classmethod
    def from_fitted(cls, parameters: np.ndarray) -> ResponseParameters:
        """The optimizer works with the logarithm of every value that must be positive."""
        return cls(*(
            float(np.exp(value)) if name in _FITTED_AS_LOG else float(value)
            for name, value in zip(cls._fields, parameters, strict=True)
        ))


_FITTED_AS_LOG = frozenset(ResponseParameters._fields) - {"vis_minus_f814w_mag", "completeness_m50"}


def vis_magnitude(f814w: np.ndarray, *, slope: float, offset: float) -> np.ndarray:
    """Mean VIS magnitude of sources with F814W magnitudes ``f814w``."""
    return TRANSFER_PIVOT_MAG + slope * (f814w - TRANSFER_PIVOT_MAG) + offset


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
    response = ResponseParameters.from_fitted(parameters)
    latent_m, latent_log_r = np.meshgrid(
        latent_magnitude, latent_log_radius, indexing="ij",
    )
    weights = np.asarray(latent_magnitude_radius_density, dtype=np.float64).ravel()
    source_magnitude = latent_m.ravel()
    source_radius = np.power(10.0, latent_log_r.ravel())
    mean_vis = vis_magnitude(
        source_magnitude, slope=response.magnitude_slope, offset=response.vis_minus_f814w_mag,
    )
    observed_radius = np.sqrt(
        np.square(response.size_scale * source_radius) + response.size_floor_arcsec**2
    )
    observed_log_radius = np.log10(observed_radius)
    radius_index = np.searchsorted(
        log_radius_edges, observed_log_radius, side="right",
    ) - 1
    magnitude_centers = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    magnitude_probability = _flux_space_magnitude_probability(
        mean_vis, response.scatter_mag, magnitude_edges,
        measurement_flux_error_uJy,
    )
    mean_surface_brightness = (
        magnitude_centers[None, :]
        + 2.5 * np.log10(2.0 * np.pi * observed_radius[:, None] ** 2)
    )
    logit = (
        (response.completeness_m50 - magnitude_centers[None, :]) / response.completeness_width_mag
        - response.surface_brightness_penalty * (mean_surface_brightness - 24.0)
    )
    completeness = 1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0)))
    contribution = (
        response.population_scale * weights[:, None]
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


@dataclass(frozen=True)
class _FittedParameters:
    """Start, prior width and bounds of the parameters of one fit; the prior is centered on the start."""

    start: np.ndarray
    prior_width: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def table(cls, *rows: tuple[float, float, float, float]) -> _FittedParameters:
        """One row per parameter: start, prior width, lower and upper bound."""
        return cls(*np.asarray(rows, dtype=np.float64).T)

    def prior_residual(self, parameters: np.ndarray) -> np.ndarray:
        return (parameters - self.start) / self.prior_width

    def minimize(self, data_residual: Callable[[np.ndarray], np.ndarray], *, max_nfev: int) -> Any:
        """Least-squares fit of the data and the prior together."""
        def residual(parameters: np.ndarray) -> np.ndarray:
            return np.concatenate((data_residual(parameters), self.prior_residual(parameters)))

        return least_squares(
            residual, self.start, bounds=(self.lower, self.upper), max_nfev=max_nfev,
            xtol=2e-9, ftol=2e-9, gtol=2e-9,
        )


#: Population scale, magnitude offset, magnitude slope, magnitude scatter.
_TRANSFER = _FittedParameters.table(
    (0.0, 0.35, math.log(0.2), math.log(5.0)),
    (0.0, 0.70, -1.5, 1.5),
    (0.0, 0.25, math.log(0.5), math.log(1.5)),
    (math.log(0.25), 0.8, math.log(0.02), math.log(1.20)),
)
#: Size scale, size floor, completeness magnitude, completeness width, surface-brightness penalty.
_SIZE_AND_COMPLETENESS = _FittedParameters.table(
    (0.0, 0.60, math.log(0.2), math.log(5.0)),
    (math.log(0.09), 0.55, math.log(0.02), math.log(0.35)),
    (25.2, 1.4, 22.0, 28.5),
    (math.log(0.40), 0.8, math.log(0.04), math.log(2.0)),
    (math.log(0.20), 1.2, math.log(0.005), math.log(5.0)),
)


@dataclass(frozen=True)
class _RadiusBins:
    """The radius bins of the fitted plane, split at the resolution limit."""

    edges: np.ndarray
    unresolved: np.ndarray
    resolved: np.ndarray
    policy: str

    @classmethod
    def split(cls, log_radius_edges: np.ndarray, radius_arcsec: float, policy: str) -> _RadiusBins:
        if policy not in UNRESOLVED_POLICIES:
            raise ValueError(f"unsupported unresolved policy: {policy}")
        edges = np.asarray(log_radius_edges, dtype=np.float64)
        threshold = math.log10(radius_arcsec)
        if policy != "keep" and not np.any(np.isclose(edges, threshold, atol=1e-10, rtol=0.0)):
            raise ValueError("unresolved radius must be an explicit histogram edge")
        return cls(
            edges=edges,
            unresolved=edges[1:] <= threshold + 1e-10,
            resolved=edges[:-1] >= threshold - 1e-10,
            policy=policy,
        )

    def residual(self, observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
        """Residuals of a magnitude-radius plane under the policy."""
        if self.policy == "keep":
            return signed_poisson_residual(observed, predicted).ravel()
        resolved = signed_poisson_residual(
            observed[:, self.resolved], predicted[:, self.resolved],
        ).ravel()
        if self.policy == "drop":
            return resolved
        unresolved = signed_poisson_residual(
            np.sum(observed[:, self.unresolved], axis=1),
            np.sum(predicted[:, self.unresolved], axis=1),
        ).ravel()
        return np.concatenate((resolved, unresolved))


@dataclass(frozen=True)
class _LatentPlane:
    """The latent population summed over redshift, per square arcminute."""

    density: np.ndarray
    magnitude: np.ndarray
    log_radius: np.ndarray

    @classmethod
    def from_cube(cls, cube: dict[str, np.ndarray]) -> _LatentPlane:
        return cls(
            density=np.sum(np.asarray(cube["density"], dtype=np.float64), axis=0),
            magnitude=np.asarray(cube["magnitude"], dtype=np.float64),
            log_radius=np.asarray(cube["log_radius"]),
        )


@dataclass(frozen=True)
class _BrightCounts:
    """The high-S/N magnitude counts, which fix the normalization and the F814W-to-VIS relation."""

    latent: _LatentPlane
    observed: np.ndarray
    bright: np.ndarray
    area_arcmin2: float
    flux_error_uJy: float

    def data_residual(self, parameters: np.ndarray) -> np.ndarray:
        scale, slope, scatter = (float(np.exp(parameters[index])) for index in (0, 2, 3))
        mean_vis = vis_magnitude(self.latent.magnitude, slope=slope, offset=float(parameters[1]))
        probability = _flux_space_magnitude_probability(
            mean_vis, scatter, EUCLID_MAG_EDGES, self.flux_error_uJy,
        )
        density = scale * np.sum(self.latent.density, axis=1) @ probability
        predicted = density * self.area_arcmin2
        return signed_poisson_residual(self.observed[self.bright], predicted[self.bright])


@dataclass(frozen=True)
class _MeasuredPlane:
    """The full magnitude-radius plane, which fixes measured size and completeness."""

    latent: _LatentPlane
    observed: np.ndarray
    bins: _RadiusBins
    transfer: np.ndarray
    area_arcmin2: float
    flux_error_uJy: float

    def all_parameters(self, parameters: np.ndarray) -> np.ndarray:
        """The frozen transfer followed by the parameters of this fit."""
        return np.concatenate((self.transfer, parameters))

    def predicted_density(self, parameters: np.ndarray) -> np.ndarray:
        density, _ = predict_euclid_histogram(
            self.latent.density, self.latent.magnitude, self.latent.log_radius,
            self.all_parameters(parameters),
            log_radius_edges=self.bins.edges,
            measurement_flux_error_uJy=self.flux_error_uJy,
        )
        return density

    def data_residual(self, parameters: np.ndarray) -> np.ndarray:
        return self.bins.residual(self.observed, self.predicted_density(parameters) * self.area_arcmin2)


def _bright_bins(magnitude_max: float) -> np.ndarray:
    centers = 0.5 * (EUCLID_MAG_EDGES[:-1] + EUCLID_MAG_EDGES[1:])
    bright = centers < magnitude_max
    if int(np.sum(bright)) < 8:
        raise ValueError("bright transfer window contains too few magnitude bins")
    return bright


def _response_errors(
    values: ResponseParameters, transfer_errors: tuple[float, ...], plane_errors: tuple[float, ...],
) -> tuple[float, ...]:
    """1-sigma errors of the physical values: an error of a logarithm is a relative error."""
    return tuple(
        error * value if name in _FITTED_AS_LOG else error
        for name, value, error in zip(
            values._fields, values, (*transfer_errors, *plane_errors), strict=True)
    )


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
    bins = _RadiusBins.split(log_radius_edges, unresolved_radius_arcsec, unresolved_policy)
    flux_error = (
        euclid_flux_error_model(euclid)
        if measurement_flux_error_uJy is None
        else float(measurement_flux_error_uJy)
    )
    if not np.isfinite(flux_error) or flux_error <= 0.0:
        raise ValueError("explicit Euclid VIS flux error is invalid")
    magnitude = np.asarray(euclid["magnitude"], dtype=np.float64)
    weight = np.asarray(euclid["weight"], dtype=np.float64)
    latent = _LatentPlane.from_cube(latent_cube)

    bright = _BrightCounts(
        latent=latent,
        observed=np.histogram(magnitude, bins=EUCLID_MAG_EDGES, weights=weight)[0],
        bright=_bright_bins(bright_transfer_magnitude_max),
        area_arcmin2=area_arcmin2,
        flux_error_uJy=flux_error,
    )
    transfer = _TRANSFER.minimize(bright.data_residual, max_nfev=800)
    plane = _MeasuredPlane(
        latent=latent,
        observed=np.histogram2d(
            magnitude, np.log10(np.asarray(euclid["radius_arcsec"], dtype=np.float64)),
            bins=(EUCLID_MAG_EDGES, bins.edges), weights=weight,
        )[0],
        bins=bins,
        transfer=np.asarray(transfer.x, dtype=np.float64),
        area_arcmin2=area_arcmin2,
        flux_error_uJy=flux_error,
    )
    response = _SIZE_AND_COMPLETENESS.minimize(plane.data_residual, max_nfev=1200)

    bright_residual = bright.data_residual(transfer.x)
    bright_dof = max(1, bright_residual.size - len(transfer.x))
    plane_residual = plane.data_residual(response.x)
    parameters = plane.all_parameters(response.x)
    dof = max(1, plane_residual.size - len(parameters))
    values = ResponseParameters.from_fitted(parameters)
    fit = EuclidResponseFit(
        **values._asdict(),
        measurement_flux_error_uJy=flux_error,
        bright_transfer_magnitude_max=float(bright_transfer_magnitude_max),
        bright_poisson_deviance=float(np.sum(bright_residual**2)),
        bright_dof=bright_dof,
        poisson_deviance=float(np.sum(plane_residual**2)),
        dof=dof,
        standard_errors=_response_errors(
            values,
            finite_covariance_errors(transfer, bright_dof),
            finite_covariance_errors(response, dof),
        ),
    )
    return fit, plane.observed, plane.predicted_density(response.x)
