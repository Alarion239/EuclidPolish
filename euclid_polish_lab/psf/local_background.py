"""The local sky, the flux and the neighbors of one star cutout.

A stamp divided by its own sum carries whatever lies around the star into the ePSF. In the 511 px cutouts of
the Q1 stars, the sum of a cutout is 2.2 to 2.4 times the light of the star (median; 1.2 to 9 for single
stars), and the median sky is 4e-7 (VIS) to 9e-7 (H) of the flux per pixel, flat from about 12 arcsec outward.
The halo of the star there is 20 to 30 times weaker, but over the whole stamp it adds up to 0.3 (VIS) to 0.8%
(H) of the light, about 60% of what a star has beyond 10 arcsec. A plain annulus would remove it, so the
annulus is corrected with the measured halo law.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
from scipy import ndimage

from euclid_polish.instrument import EUCLID
from euclid_polish.psf.wings import HaloLaw, radius_map

#: Smoothing in pixels of the image in which neighbors are looked for.
_DETECTION_SIGMA_PX = 1.5
#: A neighbor is masked with this many pixels around it.
_GROWTH_PX = 4
#: Width in arcsec of the rings whose median is the level a neighbor has to exceed.
_RING_ARCSEC = 0.5
#: Heights of the law's diffraction spikes that a neighbor has to exceed. The strongest ridge of a star is up
#: to twice the mean one, so the spikes of the star itself are not masked.
_SPIKE_ALLOWANCE = 2.0
#: Part of the star's own ring level that a neighbor has to add to it. Near a bright star the rings of its
#: image are uneven by more than the noise, and masking only their bright side would dim the wings of the
#: kernel.
_RING_ALLOWANCE = 0.5


class WingLaw(HaloLaw, Protocol):
    """Halo and diffraction spikes of a star of unit flux, per reference pixel."""

    def ridge_at(self, r: np.ndarray, /) -> np.ndarray:
        """Height of a spike of mean strength at the radii ``r`` in arcsec."""
        ...


class NoLocalBackground(ValueError):
    """The annulus of a star has too few free pixels to measure its sky."""


class StarLight(NamedTuple):
    """What :meth:`LocalBackground.measure` finds, in the units of the cutout."""

    sky: float
    """Sky level per pixel."""
    flux: float
    """Total light of the star."""
    free: np.ndarray
    """The pixels that belong to the star: measured, and not on a neighbor."""


@dataclass(frozen=True)
class LocalBackground:
    """How the sky of a star is measured.

    Parameters
    ----------
    law : WingLaw
        Halo and spikes of a star in the band of the cutouts.
    law_pixel_arcsec : float
        Side of the reference pixel of the law.
    light_beyond_aperture : float
        Share of the light of a star outside the aperture, from the same law.
    annulus_arcsec : tuple of float, optional
        Radii of the sky annulus. By default 16 to 24 arcsec: the sky is flat there, the halo is faint, and
        the annulus fits into a cutout of 511 pixels.
    aperture_arcsec : float, optional
        Radius of the aperture that gives the flux.
    neighbor_sigma : float, optional
        Height over the ring median, in units of the noise of the smoothed image, from which light is a
        neighbor.
    min_free_fraction : float, optional
        Smallest share of the annulus that must be measured and free of neighbors.
    pixel_scale_arcsec : float, optional
        Pixel side of the cutouts.
    anchor_kernel : bool, optional
        Give the finished kernel the level of the law in the annulus (:meth:`with_annulus_level`).
    """

    law: WingLaw
    law_pixel_arcsec: float
    light_beyond_aperture: float
    annulus_arcsec: tuple[float, float] = (16.0, 24.0)
    aperture_arcsec: float = 3.0
    neighbor_sigma: float = 3.0
    min_free_fraction: float = 0.2
    pixel_scale_arcsec: float = EUCLID.lr_scale_arcsec
    anchor_kernel: bool = True

    def __post_init__(self) -> None:
        inner, outer = self.annulus_arcsec
        if not 0 < self.aperture_arcsec < inner < outer:
            raise ValueError("the radii must satisfy 0 < aperture < inner < outer edge of the annulus, got "
                             f"{self.aperture_arcsec:g}, {inner:g}, {outer:g}")
        if min(self.neighbor_sigma, self.pixel_scale_arcsec, self.law_pixel_arcsec) <= 0:
            raise ValueError("neighbor_sigma and the pixel scales must be positive")
        if not 0 < self.min_free_fraction <= 1 or not 0 <= self.light_beyond_aperture < 1:
            raise ValueError("min_free_fraction must be in (0, 1] and light_beyond_aperture in [0, 1)")

    def measure(self, image: np.ndarray) -> StarLight:
        """Sky, flux and free pixels of the star in the middle of a cutout.

        With the halo ``h`` of a star of unit flux in the annulus and the share ``e`` of its light in the
        aperture, the sky ``s`` and the flux ``F`` solve ``median(annulus) = s + F h`` and
        ``sum(aperture) = n s + F e``.

        Raises
        ------
        NoLocalBackground
            If the annulus has too few free pixels.
        """
        measured = np.isfinite(image) & (image != 0)     # the mosaics have 0 where no exposure counts
        values = np.where(measured, image, 0.0).astype(np.float64)
        radius = self._radius(image.shape)
        in_annulus = (radius >= self.annulus_arcsec[0]) & (radius < self.annulus_arcsec[1])
        self._check_annulus(in_annulus & measured)
        first = self._solve(values, measured, in_annulus & measured, radius)
        free = measured & ~self._neighbors(values, measured, in_annulus & measured, radius, first[1])
        self._check_annulus(in_annulus & free)
        sky, flux = self._solve(values, measured, in_annulus & free, radius)
        return StarLight(sky=sky, flux=flux, free=free)

    def with_annulus_level(self, kernel: np.ndarray, pixel_scale: float) -> np.ndarray:
        """The kernel plus the constant that gives its annulus the halo of the law.

        :meth:`measure` gives the annulus of every star the halo of the law, but the builder does not keep it.
        Far from the star the pixels hold faint sources, so their noise is skewed, and sigma clipping moves
        the median of the stars down. In a region of 1200 stars the kernels lost 2.2e-9 to 3.7e-9 of the flux
        per 0.05 arcsec pixel, 0.23 to 0.39% of the light, and their light beyond 10 arcsec was 0.47 (VIS) and
        0.68 to 0.71 (NISP) of the halo law instead of 0.84 and 0.82 to 0.85.

        Parameters
        ----------
        kernel : ndarray, shape (H, W)
        pixel_scale : float
            Its pixel side in arcsec.

        Returns
        -------
        ndarray
            Not normalized. ``kernel`` itself if ``anchor_kernel`` is off or the stamp ends inside the
            annulus.
        """
        if not self.anchor_kernel or min(kernel.shape) / 2.0 * pixel_scale < self.annulus_arcsec[1]:
            return kernel
        radius = radius_map(kernel.shape, pixel_scale)
        annulus = (radius >= self.annulus_arcsec[0]) & (radius < self.annulus_arcsec[1])
        per_pixel = (pixel_scale / self.law_pixel_arcsec) ** 2
        halo = float(np.median(self.law.halo_at(radius[annulus]))) * per_pixel
        data = np.asarray(kernel, dtype=np.float64)
        # The constant also adds to the light that the halo is a share of.
        level = (halo * data.sum() - float(np.median(data[annulus]))) / (1.0 - halo * data.size)
        return data + level

    def _radius(self, shape: tuple[int, ...]) -> np.ndarray:
        """Distance from pixel ``shape // 2``, where the archive puts the star, in arcsec."""
        full = radius_map((2 * (shape[0] // 2) + 1, 2 * (shape[1] // 2) + 1), self.pixel_scale_arcsec)
        return full[:shape[0], :shape[1]]

    def _check_annulus(self, usable: np.ndarray) -> None:
        inner, outer = self.annulus_arcsec
        area = np.pi * (outer ** 2 - inner ** 2) / self.pixel_scale_arcsec ** 2
        if usable.sum() < self.min_free_fraction * area:
            raise NoLocalBackground(f"{usable.sum() / area:.0%} of the annulus is free")

    def _per_pixel(self) -> float:
        """Pixels of the cutout per reference pixel of the law."""
        return (self.pixel_scale_arcsec / self.law_pixel_arcsec) ** 2

    def _solve(self, values: np.ndarray, measured: np.ndarray, annulus: np.ndarray,
               radius: np.ndarray) -> tuple[float, float]:
        halo = float(np.median(self.law.halo_at(radius[annulus]))) * self._per_pixel()
        level = float(np.median(values[annulus]))
        aperture = measured & (radius < self.aperture_arcsec)
        n = int(aperture.sum())
        flux = (float(values[aperture].sum()) - n * level) / (1.0 - self.light_beyond_aperture - n * halo)
        return level - flux * halo, flux

    def _neighbors(self, values: np.ndarray, measured: np.ndarray, annulus: np.ndarray, radius: np.ndarray,
                   flux: float) -> np.ndarray:
        """Light outside the aperture above the ring median, the noise and the star's own structure."""
        smooth = ndimage.gaussian_filter(values, _DETECTION_SIGMA_PX)
        ring = (radius / _RING_ARCSEC).astype(np.int64)
        level = np.zeros(int(ring.max()) + 1)
        present = np.unique(ring[measured])
        level[present] = ndimage.median(smooth, np.where(measured, ring, -1), present)
        in_annulus = smooth[annulus]
        sky = float(np.median(in_annulus))
        noise = 1.4826 * float(np.median(np.abs(in_annulus - sky)))
        own = _RING_ALLOWANCE * np.maximum(level - sky, 0.0)
        outside = measured & (radius >= self.aperture_arcsec)
        spikes = np.zeros_like(values)
        height = _SPIKE_ALLOWANCE * max(flux, 0.0) * self._per_pixel()
        spikes[outside] = height * self.law.ridge_at(radius[outside])
        found = outside & (smooth > (level + own)[ring] + self.neighbor_sigma * noise + spikes)
        grown = ndimage.binary_dilation(found, iterations=_GROWTH_PX)
        return np.asarray(grown & (radius >= self.aperture_arcsec))


__all__ = ["LocalBackground", "NoLocalBackground", "StarLight", "WingLaw"]
