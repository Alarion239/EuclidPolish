"""Light and size of a galaxy from its fitted bulge and disk."""

from __future__ import annotations

import numpy as np
from scipy.special import gammainc, gammaincinv

from euclid_polish_lab.population.joint_galaxy.cosmology import COSMOLOGY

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


def circularized_effective_radius_arcsec(
    bulge_re: np.ndarray, bulge_q: np.ndarray, bulge_flux: np.ndarray,
    disk_re: np.ndarray, disk_q: np.ndarray, disk_flux: np.ndarray,
    *, n_bulge: float = 4.0, n_disk: float = 1.0, n_iter: int = 60,
) -> np.ndarray:
    """Per-galaxy **circularized** half-light radius (arcsec) of the combined
    bulge(n=4)+disk(n=1) profile — the size at which the network actually *sees*
    a COSMOS galaxy, and the like-for-like match to the circular curve-of-growth
    radius we measure on TNG stamps.

    It is smaller than either component's catalog radius for two reasons:
    (1) the catalog stores **major-axis** half-light radii — the circularized
    radius (circle with the half-light ellipse's area) is ``re·√q``; and
    (2) the **combined** half-light radius of a compact bulge + extended disk is
    pulled inward by the bulge, well below the disk radius for bulge-dominated
    galaxies. The combined curve of growth

        f_b·P(2n_b, b_{n_b}·(R/re_b)^{1/n_b}) + f_d·P(2n_d, b_{n_d}·(R/re_d)^{1/n_d})

    (``P`` the regularized lower incomplete gamma; ``re`` circularized) is solved
    for the ``R`` enclosing half the total bulge+disk flux by vectorized
    bisection. Fluxes are the per-band electron counts (pass VIS for the SR band).
    """
    reb = np.asarray(bulge_re, float) * np.sqrt(np.clip(np.asarray(bulge_q, float), 1e-3, 1.0))
    red = np.asarray(disk_re,  float) * np.sqrt(np.clip(np.asarray(disk_q,  float), 1e-3, 1.0))
    reb = np.where(reb > 0, reb, 1e-6)
    red = np.where(red > 0, red, 1e-6)
    fb = np.clip(np.asarray(bulge_flux, float), 0.0, None)
    fd = np.clip(np.asarray(disk_flux,  float), 0.0, None)
    ftot = fb + fd
    ftot = np.where(ftot > 0, ftot, 1.0)
    bnb = gammaincinv(2.0 * n_bulge, 0.5)
    bnd = gammaincinv(2.0 * n_disk, 0.5)

    def enclosed(R: np.ndarray) -> np.ndarray:
        pb = gammainc(2.0 * n_bulge, bnb * (R / reb) ** (1.0 / n_bulge))
        pd = gammainc(2.0 * n_disk,  bnd * (R / red) ** (1.0 / n_disk))
        return (fb * pb + fd * pd) / ftot

    lo = np.full(reb.shape, 1e-4, dtype=float)
    hi = np.full(reb.shape, 60.0, dtype=float)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        over = enclosed(mid) > 0.5
        hi = np.where(over, mid, hi)
        lo = np.where(over, lo, mid)
    return 0.5 * (lo + hi)
