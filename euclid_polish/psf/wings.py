"""The flat pedestal of the measured kernels, and its removal.

The star cutouts behind the ePSFs hold faint neighbors and a residual sky level. Without a local background
that light ends up in the kernels: they carry a flat level out to the edge of the stamp, and 6 to 9% of their
light lies beyond 5.5 arcsec, where bright stars have 1.3 to 2.9%.

:func:`flat_level` separates the level from the wings by their shape. The halo of a star falls by a factor of
50 to 100 between 5 and 20 arcsec and the pedestal does not, so a fit of *halo law plus constant* tells them
apart. Only the shape of the law enters, not its brightness, which is tied to the flux scale of the stars it
was measured on. Unlike a cut at a fixed percentile, the subtraction takes nothing from the light that follows
the shape of the halo.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Protocol

import numpy as np

#: Name of the wings of kernels that keep their pedestal.
AS_MEASURED = "as_measured"

#: Radii in arcsec between which the level and the halo are fitted. Inside, the core and its rings do not
#: follow the halo law; beyond, the taper of :meth:`euclid_polish.psf.PSF.background_cleaned` starts on a 51
#: arcsec stamp.
LEVEL_FIT_ARCSEC = (5.0, 20.5)

#: Width in arcsec of one ring of the fit.
_RING_ARCSEC = 0.5


class HaloLaw(Protocol):
    """The measured halo of a star in one band, such as ``FarFieldBand`` of :mod:`euclid_polish.sky`."""

    def halo_at(self, r: np.ndarray, /) -> np.ndarray:
        """Azimuthal median of the light at the radii ``r`` in arcsec, in any unit."""
        ...


class FlatLevel(NamedTuple):
    """What :func:`flat_level` found, in the units of the kernel per pixel."""

    level: float
    """The constant under the wings."""
    halo_scale: float
    """The kernel's own halo over the values of the law."""


def radius_map(shape: tuple[int, ...], pixel_scale: float) -> np.ndarray:
    """Distance of every pixel from the middle of a stamp, in arcsec."""
    y, x = np.indices(shape, dtype=np.float64)
    return np.hypot(y - (shape[0] - 1) / 2.0, x - (shape[1] - 1) / 2.0) * pixel_scale


def flat_level(data: np.ndarray, pixel_scale: float, law: HaloLaw, *, usable_arcsec: float) -> FlatLevel:
    """Fit ``halo_scale * law + level`` to the wings of a kernel.

    The kernel and the law are compared as medians over rings of 0.5 arcsec, because the law is an azimuthal
    median: diffraction spikes and leftover neighbors move neither.

    Parameters
    ----------
    data : ndarray, shape (H, W)
        The kernel before any taper.
    pixel_scale : float
        Its pixel side in arcsec.
    law : HaloLaw
        The halo of real stars in this band.
    usable_arcsec : float
        Radius up to which the kernel is trusted. The fit ends there or at 20.5 arcsec.

    Returns
    -------
    FlatLevel

    Raises
    ------
    ValueError
        If the usable radius is below 10 arcsec, where halo and level cannot be told apart, or if the wings do
        not contain the halo.
    """
    inner, outer = LEVEL_FIT_ARCSEC
    outer = min(outer, usable_arcsec)
    if outer < 2.0 * inner:
        raise ValueError(f"the kernel must reach {2.0 * inner:g} arcsec to separate its pedestal from its "
                         f"halo; it is usable to {outer:.2f} arcsec")
    radius = radius_map(data.shape, pixel_scale).ravel()
    values = np.asarray(data, dtype=np.float64).ravel()
    edges = np.linspace(inner, outer, int(math.ceil((outer - inner) / _RING_ARCSEC)) + 1)
    kernel, halo = [], []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        ring = np.flatnonzero((radius >= low) & (radius < high))
        kernel.append(np.median(values[ring]))
        halo.append(np.median(law.halo_at(radius[ring])))
    # The law is divided by its largest value, so that both columns of the fit are of order one.
    unit = max(halo)
    design = np.column_stack([np.asarray(halo) / unit, np.ones(len(halo))])
    (scale, level), *_ = np.linalg.lstsq(design, np.asarray(kernel), rcond=None)
    if not scale > 0:
        raise ValueError("the wings of the kernel do not contain the halo of a star "
                         f"(fitted scale {scale / unit:.3g})")
    return FlatLevel(level=float(level), halo_scale=float(scale / unit))


__all__ = ["AS_MEASURED", "LEVEL_FIT_ARCSEC", "FlatLevel", "HaloLaw", "flat_level", "radius_map"]
