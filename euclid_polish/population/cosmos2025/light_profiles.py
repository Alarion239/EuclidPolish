"""Light and size of a galaxy from its fitted bulge and disk."""

from __future__ import annotations

import numpy as np

from euclid_polish.population.joint_galaxy.cosmology import COSMOLOGY

_MAX_REDSHIFT = 15.0


def is_valid_magnitude(values: np.ndarray) -> np.ndarray:
    """Whether each value is a magnitude and not a marker of a missing one."""
    return np.isfinite(values) & (values > 5.0) & (values < 50.0)


def relative_flux(magnitude: np.ndarray) -> np.ndarray:
    """Flux in units of a source of magnitude zero, in double precision."""
    return np.power(10.0, -0.4 * magnitude.astype(np.float64))


def total_magnitude(bulge: np.ndarray, disk: np.ndarray) -> np.ndarray:
    """AB magnitude of both components together, NaN where one of them is missing."""
    valid = is_valid_magnitude(bulge) & is_valid_magnitude(disk)
    result = np.full(bulge.shape, np.nan, dtype=np.float32)
    flux = relative_flux(bulge[valid]) + relative_flux(disk[valid])
    result[valid] = (-2.5 * np.log10(flux)).astype(np.float32)
    return result


def bulge_fraction(bulge: np.ndarray, disk: np.ndarray) -> np.ndarray:
    """Fraction of the light in the bulge, NaN where a component is missing."""
    valid = is_valid_magnitude(bulge) & is_valid_magnitude(disk)
    result = np.full(bulge.shape, np.nan, dtype=np.float32)
    bulge_flux, disk_flux = relative_flux(bulge[valid]), relative_flux(disk[valid])
    result[valid] = (bulge_flux / (bulge_flux + disk_flux)).astype(np.float32)
    return result


def physical_radius_kpc(radius_arcsec: np.ndarray, redshift: np.ndarray) -> np.ndarray:
    """Proper radius in the cosmology of the population fits, NaN without a positive radius and redshift.

    The scale is interpolated on a fixed grid, because the exact one is slow for 700 000 galaxies.
    """
    result = np.full(radius_arcsec.shape, np.nan, dtype=np.float32)
    valid = (
        np.isfinite(radius_arcsec) & (radius_arcsec > 0.0)
        & np.isfinite(redshift) & (redshift > 0.0) & (redshift < _MAX_REDSHIFT)
    )
    if not np.any(valid):
        return result
    grid = np.linspace(1.0e-4, _MAX_REDSHIFT, 16_384)
    kpc_per_arcsec = COSMOLOGY.kpc_proper_per_arcmin(grid).value / 60.0
    result[valid] = (
        radius_arcsec[valid] * np.interp(redshift[valid], grid, kpc_per_arcsec)
    ).astype(np.float32)
    return result
