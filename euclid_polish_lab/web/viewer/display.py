"""Numbers and labels that every collection shows its images with."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish.photometry import mjy_per_sr_to_electrons_factor
from euclid_polish.training.target_blur import (
    TARGET_PSF_FWHM_ARCSEC,
    TARGET_PSF_FWHM_MAX_ARCSEC,
    validate_target_fwhm_arcsec,
)
from euclid_polish.visualization.color import PIVOT_WAVELENGTH_UM, RGB_SCHEMES, SOLAR_AB_MAG
from euclid_polish_lab.web.viewer.collection import Params, ViewerError

#: Band names in the channel order of every four-band cube.
BAND_NAMES: tuple[str, ...] = tuple(EUCLID.band_names)
#: Electrons at the knee of the viewer's asinh stretch.
ASINH_KNEE_E = float(EUCLID["VIS"].asinh_stretch_scale_e)
#: Pixel scales (arcsec) of the LR grid (VIS) and of the SR grid.
LR_PIXEL_SCALE = float(EUCLID.lr_scale_arcsec)
SR_PIXEL_SCALE = float(EUCLID.hr_scale_arcsec)
BHR_FWHM_PARAM = "bhr_fwhm_arcsec"
BHR_FWHM_MAX_ARCSEC = float(TARGET_PSF_FWHM_MAX_ARCSEC)


def bhr_fwhm_arcsec(params: Params) -> float:
    """The FWHM of the blur that turns HR into BHR: the viewer's slider, else that of the training target."""
    raw = params.get(BHR_FWHM_PARAM)
    try:
        fwhm = validate_target_fwhm_arcsec(TARGET_PSF_FWHM_ARCSEC if raw is None else float(raw))
    except (TypeError, ValueError) as exc:
        raise ViewerError(400, f"invalid {BHR_FWHM_PARAM}") from exc
    if fwhm > BHR_FWHM_MAX_ARCSEC:
        raise ViewerError(400, f"{BHR_FWHM_PARAM} must be <= {BHR_FWHM_MAX_ARCSEC:g}")
    return fwhm


def receptive_field_constants() -> list[dict[str, Any]]:
    """The receptive fields of WDSR networks of three depths, as annotations of every tile.

    An entry convolution, one convolution per residual block and a reconstruction convolution, each 3 pixels
    wide, see ``2 * blocks + 5`` LR pixels. The angular side keeps the annotation the same on LR and SR tiles.
    """
    fields = []
    for blocks in (8, 16, 32):
        pixels = 2 * blocks + 5
        fields.append({
            "label": f"{blocks}b", "blocks": blocks, "pixels": pixels,
            "angular_side_arcsec": pixels * LR_PIXEL_SCALE,
        })
    return fields


def color_constants() -> dict[str, Any]:
    """The calibration of each band that the color math in the browser needs.

    Sent with every ``meta`` response, so that the browser works with the same numbers as
    ``visualization/color.py``.
    """
    bands = {}
    for name in BAND_NAMES:
        band = Config.get_band(name)
        bands[name] = {
            "t_total_s": float(band.t_total_s),
            "zeropoint_ab": float(band.zeropoint_ab_e_per_s),
            # AB magnitude of one electron over the whole integration: the anchor of all Python photometry, so
            # the browser does not derive it again.
            "zeropoint_ab_e_total": float(band.sim_zeropoint_e),
            "solar_ab_mag": float(SOLAR_AB_MAG[name]),
            "pivot_um": float(PIVOT_WAVELENGTH_UM[name]),
            "asinh_scale_e": float(band.asinh_stretch_scale_e),
            # Electrons over the stack per 1 MJy/sr and per arcsec² of pixel area: a pixel of side p collects
            # this × p² (the f_ν scale of JWST images).
            "e_per_mjy_sr_arcsec2": mjy_per_sr_to_electrons_factor(band, 1.0),
        }
    return {
        "band_names": list(BAND_NAMES),
        "bands": bands,
        "rgb_scheme": list(RGB_SCHEMES["vis_nisp"]),  # [H_E, J_E, VIS]
        "default_asinh": ASINH_KNEE_E,
        # The pixel of the f_ν scale while no Euclid image in electrons is shown.
        "lr_pixscale": LR_PIXEL_SCALE,
    }


def as_hwc(array: np.ndarray, *, layout: str = "auto") -> np.ndarray:
    """An image as float32 ``(H, W, C)``; ``(H, W)`` becomes one channel.

    ``layout="chw"`` is the order of FITS cubes and ``"hwc"`` that of records and ``.npy`` files. ``"auto"``
    takes a first axis that is shorter than both others as the channels. A cube may have more than four
    channels: a network with several knees has one per band and knee.
    """
    cube = np.asarray(array, dtype=np.float32)
    if cube.ndim == 2:
        return cube[..., None]
    if cube.ndim != 3:
        raise ViewerError(415, f"expected 2-D/3-D array, got {cube.shape}")
    if layout == "chw" or (layout == "auto" and cube.shape[0] < min(cube.shape[1:])):
        return np.moveaxis(cube, 0, -1)
    return cube


def robust_display_scale(data: np.ndarray) -> float:
    """The factor that puts the bright end of an image at the white of the viewer (30 × its knee).

    For images whose unit the viewer does not know. It changes only the display, never the served values.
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
    """A label with the star regimes in lower case ("30 STARFULL members" → "30 starfull members")."""
    return re.sub(r"\bSTAR(?:FULL|LESS)\b", lambda found: found.group(0).lower(), label)
