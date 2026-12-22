"""The photometric aperture of the MER catalog: a radius of one FWHM, and the PSF of the image it is laid on.

The catalog gives the magnitude of a galaxy in this aperture. How much light lies outside it, and with that
the total flux of a simulated galaxy, follows from the assumed PSF:

``"gaussian_in_stamp"``
    A Gaussian of the catalog FWHM, in an aperture that ends at the edge of the galaxy's stamp. A point source
    has 1.067 times its aperture flux in total. In a stamp smaller than the aperture a source becomes too
    bright: 2.5 times in 11 pixels for a FWHM of 0.75 arcsec, which is 15 pixels.
``"star_growth"``
    The two Gaussians of :data:`STAR_GROWTH`, in a whole aperture. A point source has 1.314 times its aperture
    flux in total, and 49 isolated stars on Q1 mosaics have 1.323 +- 0.005. Compact galaxies get 23% more
    light than with a Gaussian, and those in small stamps lose their excess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from euclid_polish.config import Config
from euclid_polish.psf import PSF
from euclid_polish.psf.psf_library import make_gaussian_psf
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.generation.cosmos_tng_prior import GalaxyPrior

GAUSSIAN_IN_STAMP = "gaussian_in_stamp"
STAR_GROWTH_APERTURE = "star_growth"
#: The values of ``SkySimulatorConfig.vis_aperture``.
VIS_APERTURES = (GAUSSIAN_IN_STAMP, STAR_GROWTH_APERTURE)

_GAUSSIAN_SIGMA_SUPPORT = 5.0


@dataclass(frozen=True)
class DoubleGaussian:
    """Two round Gaussians with a common center and unit total.

    Parameters
    ----------
    core_sigma, wing_sigma : float
        Their widths in units of the FWHM that the MER catalog gives.
    wing_share : float
        Share of the light in the wide one.
    """

    core_sigma: float
    wing_sigma: float
    wing_share: float

    def half_support(self, fwhm_pixels: float) -> int:
        """Pixels from the center to the edge of the kernel: five widths of the wide Gaussian."""
        return int(math.ceil(_GAUSSIAN_SIGMA_SUPPORT * self.wing_sigma * fwhm_pixels))

    def kernel(self, fwhm_pixels: float) -> np.ndarray:
        """The kernel on pixels, with unit sum."""
        half = self.half_support(fwhm_pixels)
        offset = np.arange(-half, half + 1, dtype=np.float64)
        kernel = np.zeros((offset.size, offset.size))
        for sigma, share in ((self.core_sigma, 1.0 - self.wing_share), (self.wing_sigma, self.wing_share)):
            profile = np.exp(-0.5 * (offset / (sigma * fwhm_pixels)) ** 2)
            profile /= profile.sum()
            kernel += share * np.outer(profile, profile)
        return kernel.astype(np.float32)


#: Reproduces the median growth curve of 863 Q1 stars with VIS 19 to 22, whose MER aperture fluxes in 1, 2, 3
#: and 4 FWHM diameter stand as 0.522 : 1 : 1.200 : 1.284.
STAR_GROWTH = DoubleGaussian(core_sigma=0.3633, wing_sigma=0.8063, wing_share=0.491)


@dataclass(frozen=True)
class MerAperture:
    """The aperture of one galaxy.

    Parameters
    ----------
    kernel : ndarray
        The PSF of the image, with unit sum.
    fwhm_arcsec : float
        Radius of the aperture.
    source : str
        Where the kernel comes from, for the record of the galaxy.
    cut_at_stamp : bool
        Whether the aperture ends at the edge of the stamp.
    """

    kernel: np.ndarray
    fwhm_arcsec: float
    source: str
    cut_at_stamp: bool = True

    @classmethod
    def of(cls, fwhm_arcsec: float, pixel_scale: float, kind: str = GAUSSIAN_IN_STAMP) -> MerAperture:
        """The aperture for the FWHM that the catalog gives for a galaxy; ``kind`` is of VIS_APERTURES."""
        fwhm = float(fwhm_arcsec)
        if not np.isfinite(fwhm) or fwhm <= 0.0:
            raise ValueError("MER aperture FWHM must be finite and positive")
        if check_vis_aperture(kind) == STAR_GROWTH_APERTURE:
            return cls(STAR_GROWTH.kernel(fwhm / pixel_scale), fwhm, "q1_mer_photometric_fwhm_star_growth",
                       cut_at_stamp=False)
        half_support = max(1, _gaussian_half_support(fwhm, pixel_scale))
        psf = make_gaussian_psf(fwhm, pixel_scale, size=2 * half_support + 1)
        return cls(np.asarray(psf.data, dtype=np.float32), fwhm, "q1_mer_photometric_fwhm_gaussian")


def check_vis_aperture(kind: str) -> str:
    """``kind`` if it is one of VIS_APERTURES, else a ValueError."""
    if kind not in VIS_APERTURES:
        raise ValueError(f"vis_aperture must be one of {', '.join(VIS_APERTURES)}, got {kind!r}")
    return kind


def maximum_aperture_reach_pixels(
    prior: GalaxyPrior | None, vis_psf_set: PSFSet | None, pixel_scale: float,
    kind: str = GAUSSIAN_IN_STAMP,
) -> int:
    """Pixels around a galaxy that its aperture and the PSF in it can need, at most.

    A population that draws the FWHM gives its largest one. Without it the VIS kernels count, or a Gaussian
    of the nominal VIS width.
    """
    fwhm = None if prior is None else prior.maximum_aperture_fwhm_arcsec
    if fwhm is not None:
        support = (_gaussian_half_support(fwhm, pixel_scale) if kind == GAUSSIAN_IN_STAMP
                   else STAR_GROWTH.half_support(fwhm / pixel_scale))
        return int(math.ceil(fwhm / pixel_scale)) + support
    psfs = ([make_gaussian_psf(Config.get_band("VIS").psf_fwhm_arcsec, pixel_scale)]
            if vis_psf_set is None else vis_psf_set.psfs)
    return max((_kernel_reach_pixels(psf, pixel_scale) for psf in psfs), default=0)


def _gaussian_half_support(fwhm_arcsec: float, pixel_scale: float) -> int:
    sigma_pixels = fwhm_arcsec / pixel_scale / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return int(math.ceil(_GAUSSIAN_SIGMA_SUPPORT * sigma_pixels))


def _kernel_reach_pixels(psf: PSF, pixel_scale: float) -> int:
    fwhm = float(psf.fwhm_pixels("radial") * psf.pixel_scale if psf.fwhm_arcsec is None else psf.fwhm_arcsec)
    if not np.isfinite(fwhm) or fwhm <= 0.0:
        raise ValueError("VIS PSF set contains a non-positive FWHM")
    half_support = max(int(math.ceil((side - 1) / 2.0)) for side in psf.shape[:2])
    return int(math.ceil(fwhm / pixel_scale)) + half_support
