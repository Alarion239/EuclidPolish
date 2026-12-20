"""Numbers and labels that every collection shows its images with."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.photometry import mjy_per_sr_to_electrons_factor
from euclid_polish.training.target_blur import validate_target_fwhm_arcsec
from euclid_polish.web.viewer.collection import ViewerError

#: Band names + channel order shared by every collection.
BAND_NAMES: tuple[str, ...] = tuple(Config.LR_INPUT_BAND_NAMES)
BHR_FWHM_PARAM = "bhr_fwhm_arcsec"
BHR_FWHM_MAX_ARCSEC = float(Config.TARGET_PSF_FWHM_MAX_ARCSEC)


def bhr_fwhm_arcsec(
    params: Mapping[str, str],
    default: float = Config.TARGET_PSF_FWHM_ARCSEC,
) -> float:
    """Validated viewer-controlled target-preview FWHM."""
    raw = params.get(BHR_FWHM_PARAM)
    try:
        fwhm = validate_target_fwhm_arcsec(
            default if raw is None else float(raw),
        )
    except (TypeError, ValueError) as exc:
        raise ViewerError(400, f"invalid {BHR_FWHM_PARAM}") from exc
    if fwhm > BHR_FWHM_MAX_ARCSEC:
        raise ViewerError(
            400,
            f"{BHR_FWHM_PARAM} must be <= {BHR_FWHM_MAX_ARCSEC:g}",
        )
    return fwhm


def receptive_field_constants() -> list[dict[str, Any]]:
    """Return the WDSR model receptive fields used by the shared viewer.

    The main WDSR path has a 3-pixel entry convolution, one 3-pixel
    convolution per residual block, and a 3-pixel reconstruction convolution.
    The two same-padded sides of each convolution add two input pixels to the
    receptive-field side, hence ``2 * blocks + 5``.  Store the angular side as
    well as the LR-pixel side so the client can keep the annotation stable
    while changing between LR/SR/HR tiles.
    """
    fields = []
    for blocks in (8, 16, 32):
        pixels = 2 * blocks + 5
        fields.append({
            "label": f"{blocks}b",
            "blocks": blocks,
            "pixels": pixels,
            "angular_side_arcsec": pixels * float(Config.VIS_PIXEL_SCALE_ARCSEC),
        })
    return fields


def color_constants() -> dict[str, Any]:
    """The per-band calibration constants the JS renderer needs.

    Sent once with every ``meta`` response so the browser-side colour math
    (AB-flux normalisation, solar balance, Planckian-locus temperature fit)
    is computed from the exact same numbers as ``visualization/color.py``.
    """
    bands = {}
    for name in BAND_NAMES:
        b = Config.get_band(name)
        bands[name] = {
            "t_total_s": float(b.t_total_s),
            "zeropoint_ab": float(b.zeropoint_ab_e_per_s),
            # Stack zeropoint (AB mag of 1 e⁻ over the full integration) —
            # precomputed server-side so the JS magnitude readout consumes the
            # SAME BandConfig.sim_zeropoint_e anchor as all Python photometry
            # instead of re-deriving it from zeropoint_ab + t_total.
            "zeropoint_ab_e_total": float(b.sim_zeropoint_e),
            "solar_ab_mag": float(Config.Color.SOLAR_AB_MAG[name]),
            "pivot_um": float(Config.Color.PIVOT_WAVELENGTH_UM[name]),
            "asinh_scale_e": float(b.asinh_stretch_scale_e),
            # e⁻ over the stack per 1 MJy/sr, per arcsec² of pixel area: a
            # pixel of side p collects this × p² (the JWST f_ν scale).
            "e_per_mjy_sr_arcsec2": mjy_per_sr_to_electrons_factor(b, 1.0),
        }
    return {
        "band_names": list(BAND_NAMES),
        "bands": bands,
        "rgb_scheme": list(Config.Color.RGB_SCHEMES["vis_nisp"]),  # [H_E,J_E,VIS]
        "default_asinh": float(Config.STRETCH_SCALE_E),
        # Reference pixel of the f_ν scale when no Euclid e⁻ frame is shown.
        "lr_pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
    }


def as_hwc(arr: np.ndarray, *, layout: str = "auto") -> np.ndarray:
    """Normalise a FITS/record array to ``(H, W, C)`` float32.

    ``layout="chw"`` is the FITS cube convention (the band axis is NAXIS3,
    i.e. numpy axis 0) and ``"hwc"`` the record / ``.npy`` one; ``"auto"``
    treats a leading axis strictly shorter than both others as channel-first.
    Channel counts above four (multi-knee heads: ``(24, H, W)``) are kept,
    never misread as an image row. ``(H, W)`` becomes one channel.
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return a[..., None]
    if a.ndim != 3:
        raise ViewerError(415, f"expected 2-D/3-D array, got {a.shape}")
    if layout == "chw" or (
            layout == "auto" and a.shape[0] < a.shape[1] and a.shape[0] < a.shape[2]):
        return np.moveaxis(a, 0, -1)
    return a


def finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def robust_display_scale(data: np.ndarray) -> float:
    """Return a display-only factor that puts the robust bright end at white.

    The canvas viewer uses ``30 * 100`` as its default white reference.  The
    archive products have unrelated units and calibrations, so this is not a
    flux conversion or a resampling operation; native FITS values stay intact.
    """
    finite = np.asarray(data, np.float32)
    finite = finite[np.isfinite(finite)]
    positive = finite[finite > 0]
    if positive.size:
        bright = float(np.nanpercentile(positive, 99.5))
    elif finite.size:
        bright = float(np.nanpercentile(np.abs(finite), 99.5))
    else:
        bright = 1.0
    return 3000.0 / max(bright, 1e-12)


def plain_label(label: str) -> str:
    """A served label in the console's plain words: the regime names in lower
    case ("Mean of 30 STARFULL members" → "Mean of 30 starfull members")."""
    return re.sub(r"\bSTAR(?:FULL|LESS)\b", lambda m: m.group(0).lower(), str(label))
