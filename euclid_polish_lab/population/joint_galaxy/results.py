"""The fitted parameters of each stage, as frozen dataclasses."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SchechterEvolutionFit:
    """The Schechter function at redshift zero and its evolution with ``log10(1 + z)``."""

    log_phi_star: float
    m_star_0: float
    alpha: float
    m_star_log1pz_slope: float
    log_phi_log1pz_slope: float
    alpha_log1pz_slope: float
    m_star_log1pz_quadratic: float
    log_phi_log1pz_quadratic: float
    cosmic_variance_fractional_scatter: float
    poisson_deviance: float
    negative_binomial_deviance: float
    dof: int
    standard_errors: tuple[float, ...]

    @property
    def parameters(self) -> tuple[float, ...]:
        """The values that :func:`~.luminosity_function.schechter_density` takes, in its order."""
        return (
            self.log_phi_star, self.m_star_0, self.alpha,
            self.m_star_log1pz_slope, self.log_phi_log1pz_slope, self.alpha_log1pz_slope,
            self.m_star_log1pz_quadratic, self.log_phi_log1pz_quadratic,
        )


@dataclass(frozen=True)
class SizeEvolutionFit:
    """Mean log size and its scatter as functions of luminosity and redshift."""

    log10_r0_kpc: float
    magnitude_slope: float
    log1pz_slope: float
    magnitude_curvature: float
    magnitude_redshift_interaction: float
    scatter_dex: float
    scatter_magnitude_slope: float
    residual_rms_dex: float
    fitted_rows: int
    clipped_rows: int
    standard_errors: tuple[float, ...]


@dataclass(frozen=True)
class EuclidResponseFit:
    """How Euclid measures the latent population; the fields are the values of the fitted response."""

    population_scale: float
    vis_minus_f814w_mag: float
    magnitude_slope: float
    scatter_mag: float
    measurement_flux_error_uJy: float
    size_scale: float
    size_floor_arcsec: float
    completeness_m50: float
    completeness_width_mag: float
    surface_brightness_penalty: float
    bright_transfer_magnitude_max: float
    bright_poisson_deviance: float
    bright_dof: int
    poisson_deviance: float
    dof: int
    standard_errors: tuple[float, ...]


def fit_payload(fit: Any) -> dict[str, Any]:
    """Convert a fit dataclass to a JSON-safe mapping."""
    return asdict(fit)
