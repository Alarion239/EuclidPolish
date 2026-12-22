"""Gaussian smoothing for synthetic HR supervision and references."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

from euclid_polish import _training_defaults as defaults
from euclid_polish.instrument import EUCLID
from euclid_polish.sky.observation.observation_config import EXACT

# Finite support for the otherwise infinite Gaussian. The discrete radius is
# the nearest whole pixel to 7 sigma (with a one-pixel minimum for non-zero
# blur), matching scipy.ndimage's truncate convention.
TARGET_GAUSSIAN_RADIUS_SIGMA = 7.0
# FWHM (arcsec) of the Gaussian that blurs the training and evaluation target: the default of the setting
# target_psf_fwhm_arcsec.
TARGET_PSF_FWHM_ARCSEC = defaults.TARGET_PSF_FWHM_ARCSEC
# Largest target FWHM (arcsec) that training and the viewer accept.
TARGET_PSF_FWHM_MAX_ARCSEC = 2.0


def validate_target_fwhm_arcsec(value: float) -> float:
    """Return a checked target Gaussian FWHM in arcseconds."""
    fwhm = float(value)
    if (
        not math.isfinite(fwhm) or fwhm < 0.0
        or fwhm > TARGET_PSF_FWHM_MAX_ARCSEC
    ):
        raise ValueError(
            "target_psf_fwhm_arcsec must be finite and in [0, "
            f"{TARGET_PSF_FWHM_MAX_ARCSEC:g}]"
        )
    return fwhm


def check_star_blur(star_positions: str, target_fwhm_arcsec: float) -> None:
    """Raise a ValueError for stars at their exact position with a target blur other than the default."""
    if star_positions == EXACT and target_fwhm_arcsec != TARGET_PSF_FWHM_ARCSEC:
        raise ValueError(f"star_positions={EXACT!r} needs target_fwhm_arcsec={TARGET_PSF_FWHM_ARCSEC:g}, "
                         f"the blur its star patches are made for, got {target_fwhm_arcsec:g}")


def target_sigma_pixels(
    fwhm_arcsec: float = TARGET_PSF_FWHM_ARCSEC,
    pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec,
) -> float:
    """Convert a target FWHM in arcseconds to Gaussian sigma in pixels."""
    fwhm = validate_target_fwhm_arcsec(fwhm_arcsec)
    scale = float(pixel_scale_arcsec)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("pixel_scale_arcsec must be finite and > 0")
    return fwhm / scale / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def target_kernel_radius_pixels(
    fwhm_arcsec: float = TARGET_PSF_FWHM_ARCSEC,
    pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec,
) -> int:
    """Discrete Gaussian support radius corresponding to 7 sigma."""
    sigma = target_sigma_pixels(fwhm_arcsec, pixel_scale_arcsec)
    if sigma <= 0.0:
        return 0
    return max(1, int(TARGET_GAUSSIAN_RADIUS_SIGMA * sigma + 0.5))


def blur_target_array(
    data: np.ndarray,
    fwhm_arcsec: float = TARGET_PSF_FWHM_ARCSEC,
    *,
    pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec,
) -> np.ndarray:
    """Apply a per-channel, normalized Gaussian target PSF.

    ``data`` is ``(H, W, C)`` (or a 2-D single-channel plane). The blur is
    applied only over spatial axes with reflective boundaries and truncated at
    a radius of 7 sigma; channels never mix. A zero FWHM returns a float32 copy
    without modifying the input.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"target array must be 2-D or 3-D, got {arr.shape}")
    sigma = target_sigma_pixels(fwhm_arcsec, pixel_scale_arcsec)
    if sigma <= 0.0:
        return np.array(arr, dtype=np.float32, copy=True)
    axes_sigma = (sigma, sigma, 0.0) if arr.ndim == 3 else (sigma, sigma)
    return np.asarray(
        # ``mirror`` matches TensorFlow's REFLECT padding (the edge sample is
        # not duplicated), keeping the NumPy and graph paths identical.
        gaussian_filter(
            arr,
            sigma=axes_sigma,
            mode="mirror",
            truncate=TARGET_GAUSSIAN_RADIUS_SIGMA,
        ),
        dtype=np.float32,
    )
