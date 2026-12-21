"""Density cubes of the population: intrinsic, and as drawn for TNG rendering."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from euclid_polish_lab.population.joint_galaxy.cosmology import (
    COSMOLOGY,
    comoving_volume_per_arcmin2,
)
from euclid_polish_lab.population.joint_galaxy.euclid_response import vis_magnitude
from euclid_polish_lab.population.joint_galaxy.grids import (
    LATENT_LOG_RE_EDGES,
    LATENT_MAG_EDGES,
    LATENT_Z_EDGES,
    TNG_DRAW_VIS_MAG_EDGES,
)
from euclid_polish_lab.population.joint_galaxy.luminosity_function import schechter_density
from euclid_polish_lab.population.joint_galaxy.results import (
    EuclidResponseFit,
    SchechterEvolutionFit,
    SizeEvolutionFit,
)


def latent_population_cube(
    lf_fit: SchechterEvolutionFit,
    size_fit: SizeEvolutionFit,
    *,
    z_edges: np.ndarray = LATENT_Z_EDGES,
    magnitude_edges: np.ndarray = LATENT_MAG_EDGES,
    log_radius_edges: np.ndarray = LATENT_LOG_RE_EDGES,
) -> dict[str, np.ndarray]:
    """Evaluate the intrinsic density on a deterministic quadrature grid."""
    z = 0.5 * (z_edges[:-1] + z_edges[1:])
    magnitude = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    log_radius = 0.5 * (log_radius_edges[:-1] + log_radius_edges[1:])
    lf_density = schechter_density(lf_fit.parameters, z, magnitude)
    zm_density = (
        lf_density * comoving_volume_per_arcmin2(z)[:, None] * np.diff(z_edges)[:, None]
        * np.diff(magnitude_edges)[None, :]
    )
    absolute_like = (
        magnitude[None, :] - COSMOLOGY.distmod(z).value[:, None]
    )
    magnitude_coordinate = absolute_like + 20.0
    redshift_coordinate = np.log10(1.0 + z)[:, None]
    mean_log_kpc = (
        size_fit.log10_r0_kpc
        + size_fit.magnitude_slope * magnitude_coordinate
        + size_fit.log1pz_slope * redshift_coordinate
        + size_fit.magnitude_curvature * magnitude_coordinate**2
        + size_fit.magnitude_redshift_interaction
        * magnitude_coordinate * redshift_coordinate
    )
    scatter = size_fit.scatter_dex * np.exp(
        np.clip(
            size_fit.scatter_magnitude_slope * magnitude_coordinate,
            -3.0, 3.0,
        )
    )
    kpc_per_arcsec = COSMOLOGY.kpc_proper_per_arcmin(z).value / 60.0
    mean_log_arcsec = mean_log_kpc - np.log10(kpc_per_arcsec)[:, None]
    upper = (
        log_radius_edges[None, None, 1:] - mean_log_arcsec[:, :, None]
    ) / scatter[:, :, None]
    lower = (
        log_radius_edges[None, None, :-1] - mean_log_arcsec[:, :, None]
    ) / scatter[:, :, None]
    radius_probability = ndtr(upper) - ndtr(lower)
    cube = zm_density[:, :, None] * radius_probability
    return {
        "density": cube,
        "z": z,
        "magnitude": magnitude,
        "log_radius": log_radius,
        "z_edges": z_edges,
        "magnitude_edges": magnitude_edges,
        "log_radius_edges": log_radius_edges,
    }


def tng_draw_population_cube(
    latent_cube: dict[str, np.ndarray],
    response_fit: EuclidResponseFit,
    *,
    vis_magnitude_edges: np.ndarray = TNG_DRAW_VIS_MAG_EDGES,
) -> dict[str, np.ndarray]:
    """Project the latent population into pre-observation TNG draw space.

    Only the fitted F814W-to-true-VIS transfer and Euclid field normalization
    enter.  MER size broadening, catalog completeness, radius censoring, and
    the empirical Euclid measurement-error curve are deliberately excluded;
    those effects belong after TNG rendering.
    """
    latent_magnitude = np.asarray(latent_cube["magnitude"], dtype=np.float64)
    mean_vis = vis_magnitude(
        latent_magnitude, slope=response_fit.magnitude_slope, offset=response_fit.vis_minus_f814w_mag,
    )
    intrinsic_scatter = float(response_fit.scatter_mag)
    upper = (
        vis_magnitude_edges[None, 1:] - mean_vis[:, None]
    ) / intrinsic_scatter
    lower = (
        vis_magnitude_edges[None, :-1] - mean_vis[:, None]
    ) / intrinsic_scatter
    magnitude_probability = ndtr(upper) - ndtr(lower)
    density = response_fit.population_scale * np.einsum(
        "zmr,mv->zvr",
        np.asarray(latent_cube["density"], dtype=np.float64),
        magnitude_probability,
        optimize=True,
    )
    return {
        "density": density,
        "z": np.asarray(latent_cube["z"], dtype=np.float64),
        "z_edges": np.asarray(latent_cube["z_edges"], dtype=np.float64),
        "vis_magnitude": 0.5 * (
            vis_magnitude_edges[:-1] + vis_magnitude_edges[1:]
        ),
        "vis_magnitude_edges": np.asarray(
            vis_magnitude_edges, dtype=np.float64,
        ),
        "log_radius": np.asarray(
            latent_cube["log_radius"], dtype=np.float64,
        ),
        "log_radius_edges": np.asarray(
            latent_cube["log_radius_edges"], dtype=np.float64,
        ),
    }
