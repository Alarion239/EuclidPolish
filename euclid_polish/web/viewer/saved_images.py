"""Images of a saved JWST × Euclid pair or NEXUS tile, and how the viewer shows those of JWST."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from euclid_polish.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish.web.viewer.collection import ViewerError
from euclid_polish.web.viewer.display import as_hwc, finite_float
from euclid_polish.web.viewer.headers import as_image_hdu

FIELD_ID = re.compile(r"^[A-Za-z0-9._-]{1,220}$")


def product_path(directory: str, relative: object) -> str:
    """Resolve a manifest FITS path below one saved-pair directory."""
    if not isinstance(relative, str) or not relative:
        raise ViewerError(404, "paired field product is missing")
    root = os.path.realpath(directory)
    path = os.path.realpath(os.path.join(root, relative))
    if os.path.commonpath((root, path)) != root or not os.path.isfile(path):
        raise ViewerError(404, "paired field product is missing")
    return path


def read_sky_image(path: str) -> tuple[np.ndarray, Any, Any]:
    """Read the first usable celestial image from a cached pair FITS file."""
    try:
        with fits.open(path, memmap=False) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0]).header
            for raw_hdu in hdul:
                hdu = as_image_hdu(raw_hdu)
                if hdu is None:
                    continue
                data = hdu.data
                if data is None or np.ndim(data) != 2:
                    continue
                header = hdu.header.copy()
                try:
                    wcs = WCS(header).celestial
                    if not wcs.has_celestial:
                        wcs = WCS(primary).celestial
                    if wcs.has_celestial:
                        return np.asarray(data, np.float32), header, wcs
                except Exception:  # noqa: BLE001 - heterogeneous archive headers
                    continue
    except OSError as exc:
        raise ViewerError(404, "paired field FITS is unreadable") from exc
    raise ViewerError(404, "paired field FITS has no celestial image")


def read_cube_and_header(path: str) -> tuple[np.ndarray, fits.Header]:
    """A 2-D image or a small channel-first cube from a pair product, plus
    the header of the HDU it came from (its WCS and ``BUNIT``)."""
    try:
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                data = getattr(hdu, "data", None)
                if data is None or np.ndim(data) not in (2, 3):
                    continue
                return (as_hwc(np.asarray(data, np.float32), layout="chw"),
                        hdu.header.copy())
    except OSError as exc:
        raise ViewerError(404, "paired field FITS is unreadable") from exc
    raise ViewerError(404, "paired field FITS has no image cube")


def read_cube(path: str) -> np.ndarray:
    """Read a 2-D image or a small channel-first cube from a pair product."""
    return read_cube_and_header(path)[0]


def lr_wcs(directory: str, relative: object) -> dict[str, Any] | None:
    """WCS of a pair/tile LR product (the HDU :func:`_pair_cube` reads)."""
    try:
        return celestial_wcs_keywords(read_cube_and_header(product_path(directory, relative))[1])
    except ViewerError:
        return None


def manifest_position(manifest: Mapping[str, Any]) -> dict[str, float]:
    """``{"ra", "dec"}`` of a pair/tile manifest (``ra_deg``/``dec_deg``)."""
    ra, dec = finite_float(manifest.get("ra_deg")), finite_float(manifest.get("dec_deg"))
    return {"ra": ra, "dec": dec} if ra is not None and dec is not None else {}


def blur_to_sr_pixel(
    cube: np.ndarray,
    info: Mapping[str, Any],
    *,
    sr_pixel_scale_arcsec: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a Gaussian whose FWHM is one SR pixel to native-grid JWST.

    The comparison tier deliberately stays on the JWST grid.  Converting the
    angular SR-pixel width to a native-JWST sigma avoids silently resampling
    either image, while the copied display scale ensures the native and
    blurred JWST tiers differ only by this convolution.
    """
    jwst_pixel_scale = float(info.get("pixscale", 0.0))
    if not math.isfinite(jwst_pixel_scale) or jwst_pixel_scale <= 0:
        raise ViewerError(404, "JWST pixel scale is unavailable for SR-matched blur")
    if not math.isfinite(sr_pixel_scale_arcsec) or sr_pixel_scale_arcsec <= 0:
        raise ViewerError(500, "SR pixel scale is invalid")

    sigma_pixels = (
        sr_pixel_scale_arcsec
        / jwst_pixel_scale
        / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    )
    source = np.asarray(cube, dtype=np.float32)
    sigma = (sigma_pixels, sigma_pixels, 0.0)
    finite = np.isfinite(source)
    if np.all(finite):
        blurred = gaussian_filter(source, sigma=sigma, mode="reflect")
    else:
        # FITS/WCS cutouts can carry NaN rims.  Normalised convolution keeps
        # them from poisoning neighbouring valid pixels, then restores the
        # original invalid footprint rather than inventing sky coverage.
        values = gaussian_filter(np.where(finite, source, 0.0), sigma=sigma, mode="reflect")
        weights = gaussian_filter(finite.astype(np.float32), sigma=sigma, mode="reflect")
        blurred = np.full_like(source, np.nan)
        np.divide(values, weights, out=blurred, where=weights > 1e-6)
        blurred[~finite] = np.nan

    blurred_info = dict(info)
    blurred_info["label"] = (
        f"{info.get('label') or 'JWST'} · Gaussian blur · "
        f"FWHM {sr_pixel_scale_arcsec:.3f}\" (1 SR px)"
    )
    return np.asarray(blurred, dtype=np.float32), blurred_info


def filter_wavelength_um(entry: Mapping[str, Any]) -> float:
    """Approximate a JWST filter pivot from its standard ``F###`` name."""
    text = str(entry.get("filter") or "").upper()
    match = re.search(r"F(\d{3,4})", text)
    return float(match.group(1)) / 100.0 if match else math.inf


def approximate_color_band(entry: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Describe a JWST filter for display-only temperature colouring.

    Archive products can be expressed in different calibrated surface-brightness
    units and need their actual throughput curves for photometric colour work.
    The viewer therefore uses only the wavelength encoded in ``F###`` as an
    effective pivot and marks this path display-only.
    """
    name = str(entry.get("filter") or "").strip().upper()
    pivot_um = filter_wavelength_um(entry)
    if not name or not math.isfinite(pivot_um):
        return None
    return name, {
        "pivot_um": pivot_um,
        # The JS temperature renderer only needs a relative normalisation.
        # Avoid exposing a fictitious JWST AB zero point or magnitude readout.
        "zeropoint_ab_e_total": 1.0,
        "display_only": True,
    }
