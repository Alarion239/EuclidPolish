"""Images of a saved JWST × Euclid pair or NEXUS tile, and how the viewer shows those of JWST."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from euclid_polish.io import fits_values
from euclid_polish.io.tolerant import finite
from euclid_polish_lab.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish_lab.web.viewer.collection import Served, ViewerError
from euclid_polish_lab.web.viewer.display import as_hwc
from euclid_polish_lab.web.viewer.headers import pixel_scale_of

FIELD_ID = re.compile(r"^[A-Za-z0-9._-]{1,220}$")
_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def product_path(directory: str, relative: object) -> str:
    """The file that a manifest names, which must lie inside the folder of its pair."""
    if not isinstance(relative, str) or not relative:
        raise ViewerError(404, "paired field product is missing")
    root = os.path.realpath(directory)
    path = os.path.realpath(os.path.join(root, relative))
    if os.path.commonpath((root, path)) != root or not os.path.isfile(path):
        raise ViewerError(404, "paired field product is missing")
    return path


def read_sky_image(path: str) -> tuple[np.ndarray, WCS]:
    """The first 2-D image of a file that has a celestial WCS, in its own or in the primary header."""
    try:
        with fits.open(path, memmap=False) as hdul:
            primary = fits_values.image_hdu(hdul).header
            for hdu in hdul:
                if not isinstance(hdu, fits_values.ImageHdu) or hdu.data is None or np.ndim(hdu.data) != 2:
                    continue
                try:
                    wcs = WCS(hdu.header).celestial
                    if not wcs.has_celestial:
                        wcs = WCS(primary).celestial
                    if wcs.has_celestial:
                        return np.asarray(hdu.data, np.float32), wcs
                except Exception:  # noqa: BLE001 - archive headers vary
                    continue
    except OSError as exc:
        raise ViewerError(404, "paired field FITS is unreadable") from exc
    raise ViewerError(404, "paired field FITS has no celestial image")


def read_cube_and_header(path: str) -> tuple[np.ndarray, fits.Header]:
    """The first image or channel-first cube of a file as ``(H, W, C)``, with its header."""
    try:
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                if not isinstance(hdu, fits_values.ImageHdu) or hdu.data is None:
                    continue
                data = np.asarray(hdu.data)
                if data.ndim in (2, 3):
                    return as_hwc(data, layout="chw"), hdu.header.copy()
    except OSError as exc:
        raise ViewerError(404, "paired field FITS is unreadable") from exc
    raise ViewerError(404, "paired field FITS has no image cube")


def lr_wcs(directory: str, relative: object) -> dict[str, Any] | None:
    """The WCS keywords of an LR product, None when the file is missing or has none."""
    try:
        return celestial_wcs_keywords(read_cube_and_header(product_path(directory, relative))[1])
    except ViewerError:
        return None


def manifest_position(manifest: Mapping[str, Any]) -> dict[str, float]:
    """``{"ra", "dec"}`` of the manifest of a pair or tile, empty when it has no position."""
    ra, dec = finite(manifest.get("ra_deg")), finite(manifest.get("dec_deg"))
    return {"ra": ra, "dec": dec} if ra is not None and dec is not None else {}


def jwst_pixel_scale(metadata: object, source: fits.Header | WCS) -> float:
    """The pixel scale (arcsec) that was recorded with a JWST image, else that of its WCS."""
    scales = metadata.get("pixel_scale_arcsec") if isinstance(metadata, Mapping) else None
    scale = finite(scales[0]) if isinstance(scales, list) and scales else None
    if scale is None or scale <= 0:
        # Without its numerical noise, so that filters of one camera have equal scales.
        scale = round(pixel_scale_of(source), 9)
    if scale <= 0:
        raise ViewerError(415, "the JWST image has no pixel scale in its manifest or its WCS")
    return scale


def blur_to_sr_pixel(served: Served, sr_pixel_scale_arcsec: float) -> Served:
    """A JWST image convolved with a Gaussian whose FWHM is one SR pixel.

    The image stays on its own pixel grid and keeps its display scale, so the two JWST tiers differ only by
    this convolution.
    """
    cube, info = served
    if not math.isfinite(sr_pixel_scale_arcsec) or sr_pixel_scale_arcsec <= 0:
        raise ViewerError(500, "SR pixel scale is invalid")
    sigma_pixels = sr_pixel_scale_arcsec / float(info["pixscale"]) / _FWHM_PER_SIGMA
    label = f"{info['label']} · Gaussian blur · FWHM {sr_pixel_scale_arcsec:.3f}\" (1 SR px)"
    return _smoothed(cube, (sigma_pixels, sigma_pixels, 0.0)), {**info, "label": label}


def _smoothed(cube: np.ndarray, sigma: tuple[float, float, float]) -> np.ndarray:
    """``cube`` after a Gaussian filter that ignores its NaN pixels and leaves them NaN."""
    valid = np.isfinite(cube)
    if np.all(valid):
        return gaussian_filter(cube, sigma=sigma, mode="reflect")
    values = gaussian_filter(np.where(valid, cube, 0.0), sigma=sigma, mode="reflect")
    weights = gaussian_filter(valid.astype(np.float32), sigma=sigma, mode="reflect")
    blurred = np.full_like(cube, np.nan)
    np.divide(values, weights, out=blurred, where=weights > 1e-6)
    blurred[~valid] = np.nan
    return blurred


def filter_wavelength_um(entry: Mapping[str, Any]) -> float:
    """The wavelength (µm) that the name of a JWST filter (``F###``) encodes, infinity without one."""
    match = re.search(r"F(\d{3,4})", str(entry.get("filter") or "").upper())
    return float(match.group(1)) / 100.0 if match else math.inf


def approximate_color_band(entry: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """``(name, color constants)`` of a JWST filter for the temperature colors of the viewer.

    They are for display only: the pivot is the wavelength in the filter's name and the zeropoint is one,
    because photometric colors would need the throughput curves.
    """
    name = str(entry.get("filter") or "").strip().upper()
    pivot_um = filter_wavelength_um(entry)
    if not name or not math.isfinite(pivot_um):
        return None
    return name, {"pivot_um": pivot_um, "zeropoint_ab_e_total": 1.0, "display_only": True}
