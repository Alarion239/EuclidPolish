"""The photometric aperture of the MER catalog: a radius of one FWHM, and a Gaussian PSF of that FWHM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from euclid_polish.config import Config
from euclid_polish.psf import PSF
from euclid_polish.psf.psf_library import make_gaussian_psf
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.generation.cosmos_tng_prior import JointGalaxyPopulationPrior
from euclid_polish.sky.generation.galaxy_record import GalaxyPrior

_GAUSSIAN_SIGMA_SUPPORT = 5.0


@dataclass(frozen=True)
class MerAperture:
    """The aperture of one galaxy: kernel with unit sum, FWHM in arcsec, and the name of their source."""

    kernel: np.ndarray
    fwhm_arcsec: float
    source: str

    @classmethod
    def of(cls, fwhm_arcsec: float, pixel_scale: float) -> MerAperture:
        """The aperture for the FWHM that the catalog gives for a galaxy."""
        fwhm = float(fwhm_arcsec)
        if not np.isfinite(fwhm) or fwhm <= 0.0:
            raise ValueError("MER aperture FWHM must be finite and positive")
        half_support = max(1, _gaussian_half_support(fwhm, pixel_scale))
        psf = make_gaussian_psf(fwhm, pixel_scale, size=2 * half_support + 1)
        return cls(np.asarray(psf.data, dtype=np.float32), fwhm, "q1_mer_photometric_fwhm_gaussian")


def maximum_aperture_reach_pixels(
    prior: GalaxyPrior | None, vis_psf_set: PSFSet | None, pixel_scale: float,
) -> int:
    """Pixels around a galaxy that its aperture and the PSF in it can need, at most.

    The joint prior draws the FWHM, so its largest one counts. Other priors use the VIS kernels, or a
    Gaussian of the nominal VIS width without them.
    """
    if isinstance(prior, JointGalaxyPopulationPrior):
        fwhm = prior.aperture_fwhm_distribution.maximum_arcsec
        return int(math.ceil(fwhm / pixel_scale)) + _gaussian_half_support(fwhm, pixel_scale)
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
