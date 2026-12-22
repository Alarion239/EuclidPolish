"""Bringing the outputs of networks with different training targets to one common resolution.

A network aims for the scene smoothed with a Gaussian of its own width (``target_psf_fwhm_arcsec``). Two
networks with different widths can only be compared after both outputs are smoothed to one common width, with
the truth smoothed once to that width.

The missing smoothing is a Gaussian whose FWHM is the quadrature difference of the two widths, but not one
sampled on the pixels: sampled Gaussians this narrow do not add in quadrature. A star smoothed to
0.066 arcsec and then with the sampled Gaussian of 0.075 arcsec comes out 11% too high at its peak on pixels
of 0.05 arcsec, so a perfect network would seem to be wrong. :func:`missing_kernel` is therefore the kernel
that turns the one sampled target into the other.
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter1d

from euclid_polish.forward.record_sets.files import file_path
from euclid_polish.forward.record_sets.observation import ABSENT_SETTINGS, read_recorded_observation
from euclid_polish.instrument import EUCLID
from euclid_polish.sky.observation.observation_config import EXACT
from euclid_polish.training.origin import ORIGIN_FILENAME, read_origin
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.target_blur import (
    TARGET_GAUSSIAN_RADIUS_SIGMA,
    TARGET_PSF_FWHM_ARCSEC,
    target_kernel_radius_pixels,
    target_sigma_pixels,
    validate_target_fwhm_arcsec,
)

ORIGIN_KEY = "target_psf_fwhm_arcsec"
#: Widths closer than this are the same (arcsec).
_SAME = 1e-9
#: Below this the transform of the trained target is rounding noise. That of the wider common target is
#: smaller still, so nothing is lost there.
_SMALLEST_TRANSFER = 1e-9
#: Weights of the kernel that are left out at its ends.
_SMALLEST_WEIGHT = 1e-12


def trained_target_fwhm(member_dir: str) -> tuple[float, bool]:
    """The FWHM of the target a network was trained on, and whether its ``origin.json`` says it.

    A file without the setting has the value that :meth:`TrainingRecipe.from_origin
    <euclid_polish.training.recipe.TrainingRecipe.from_origin>` reads there, the one that continuing the
    network would use.

    Raises
    ------
    ValueError
        If there is no ``origin.json``, or it says that the width is unknown: training pairs of the user's
        own need not name one.
    """
    origin = read_origin(member_dir)
    if not origin:
        raise ValueError(f"{member_dir} has no {ORIGIN_FILENAME}, so the width of its target is "
                         "unknown")
    if ORIGIN_KEY not in origin:
        return TrainingRecipe.from_origin(origin).scene.target_psf_fwhm_arcsec, False
    if origin[ORIGIN_KEY] is None:
        raise ValueError(f"{ORIGIN_FILENAME} of {member_dir} gives no {ORIGIN_KEY}: the width of its target "
                         "is unknown")
    return validate_target_fwhm_arcsec(origin[ORIGIN_KEY]), True


def narrowest_truth(records_dir: str) -> float:
    """The smallest width (arcsec) to which the ``hr_test`` records can be smoothed.

    They hold the scene before any smoothing, so mostly 0. A star at an exact position between pixels is
    stored as weights made for the smoothing of the default target: after that it is right to 1e-5 of its
    peak, after 0.10 arcsec to 6%, and after less it shows the negative weights.
    """
    recorded = read_recorded_observation(file_path(records_dir, "hr", "test"))
    settings = {**ABSENT_SETTINGS, **({} if recorded is None else recorded.settings)}
    return TARGET_PSF_FWHM_ARCSEC if settings["star_positions"] == EXACT else 0.0


def missing_fwhm(trained: float, common: float) -> float:
    """The quadrature difference of two widths (arcsec).

    Raises
    ------
    ValueError
        If the network's target is wider than the common one: an output cannot be sharpened.
    """
    trained, common = validate_target_fwhm_arcsec(trained), validate_target_fwhm_arcsec(common)
    if trained > common + _SAME:
        raise ValueError(f"the target of the network has FWHM {trained:g} arcsec, wider than the common "
                         f"{common:g} arcsec; choose a common width of at least {trained:g}")
    return math.sqrt(max(common ** 2 - trained ** 2, 0.0))


def _sampled_gaussian(fwhm: float, scale: float, side: int) -> np.ndarray:
    """The kernel that :func:`~euclid_polish.training.target_blur.blur_target_array` applies along an axis."""
    point = np.zeros(side)
    point[side // 2] = 1.0
    sigma = target_sigma_pixels(fwhm, scale)
    return point if sigma <= 0 else gaussian_filter1d(point, sigma, mode="constant",
                                                      truncate=TARGET_GAUSSIAN_RADIUS_SIGMA)


@cache
def missing_kernel(trained: float, common: float, pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec
                   ) -> np.ndarray:
    """The weights along one axis that turn a target of FWHM ``trained`` into one of FWHM ``common``.

    Returns
    -------
    ndarray, shape (2 n + 1,)
        Symmetric, with sum 1; ``[1]`` for equal widths.
    """
    if missing_fwhm(trained, common) <= _SAME:
        return np.ones(1)
    side = 8 * target_kernel_radius_pixels(common, pixel_scale_arcsec) + 129
    have, want = (np.fft.rfft(np.fft.ifftshift(_sampled_gaussian(fwhm, pixel_scale_arcsec, side))).real
                  for fwhm in (trained, common))
    kept = have > _SMALLEST_TRANSFER
    ratio = np.divide(want, have, out=np.zeros_like(want), where=kept)
    kernel = np.fft.fftshift(np.fft.irfft(ratio, side))
    middle = side // 2
    reach = int(np.abs(np.flatnonzero(np.abs(kernel) > _SMALLEST_WEIGHT) - middle).max())
    kernel = kernel[middle - reach:middle + reach + 1]
    return kernel / kernel.sum()


def to_common_width(output_e: np.ndarray, trained: float, common: float,
                    pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec) -> np.ndarray:
    """Smooth a network's output from the width of its target to the common one.

    Parameters
    ----------
    output_e : ndarray, shape (H, W, C)
        Electrons, not a stretched image: only the light adds linearly.
    trained, common : float
        FWHM of the network's target and of the comparison, arcsec.
    pixel_scale_arcsec : float
        Of ``output_e``.

    Returns
    -------
    ndarray of float64, shape (H, W, C)
        The edges are mirrored as for the target. Two symmetric kernels with mirrored edges act like one, so
        the edge pixels of a perfect output are right too.
    """
    out = np.asarray(output_e, np.float64)
    kernel = missing_kernel(float(trained), float(common), float(pixel_scale_arcsec))
    for axis in (0, 1):
        out = convolve1d(out, kernel, axis=axis, mode="mirror")
    return out
