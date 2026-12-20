"""Headers, positions and pixels of the FITS files of the tiles."""

from __future__ import annotations

import os
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.io import fits_values

_HEADERS: OrderedDict[tuple[str, int, str], fits.Header | None] = OrderedDict()


def read_header(path: Path | str, hdu: int | str = 0) -> fits.Header | None:
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        return None
    key = (os.fspath(path), stamp, str(hdu))
    if key in _HEADERS:
        _HEADERS.move_to_end(key)
        return _HEADERS[key]
    try:
        header: fits.Header | None = fits.getheader(path, hdu)
    except (OSError, IndexError, KeyError, ValueError):
        header = None
    _HEADERS[key] = header
    while len(_HEADERS) > 2048:
        _HEADERS.popitem(last=False)
    return header


def celestial(header: fits.Header | None) -> WCS | None:
    if header is None:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(header).celestial
    except Exception:  # noqa: BLE001 - heterogeneous archive headers
        return None
    return wcs if wcs.has_celestial else None


def centre(wcs: WCS | None, shape: tuple[int, int]) -> tuple[float | None, float | None]:
    if wcs is None:
        return None, None
    ra, dec = wcs.pixel_to_world_values((shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0)
    return float(ra) % 360.0, float(dec)


def wcs_only_header(header: fits.Header | None) -> fits.Header | None:
    """A clean 2-D celestial header (CD form) of ``header``'s WCS."""
    wcs = celestial(header)
    if wcs is None:
        return None
    matrix = np.asarray(wcs.pixel_scale_matrix, np.float64)
    out = fits.Header()
    out["CTYPE1"], out["CTYPE2"] = str(wcs.wcs.ctype[0]), str(wcs.wcs.ctype[1])
    out["CRVAL1"], out["CRVAL2"] = float(wcs.wcs.crval[0]), float(wcs.wcs.crval[1])
    out["CRPIX1"], out["CRPIX2"] = float(wcs.wcs.crpix[0]), float(wcs.wcs.crpix[1])
    out["CD1_1"], out["CD1_2"] = float(matrix[0, 0]), float(matrix[0, 1])
    out["CD2_1"], out["CD2_2"] = float(matrix[1, 0]), float(matrix[1, 1])
    out["RADESYS"] = "ICRS"
    return out


def shifted_header(header: fits.Header | None, dx: float, dy: float) -> fits.Header | None:
    """WCS of a crop whose pixel (0, 0) is source pixel ``(dx, dy)``."""
    out = wcs_only_header(header)
    if out is None:
        return None
    out["CRPIX1"] = fits_values.number(out, "CRPIX1") - float(dx)
    out["CRPIX2"] = fits_values.number(out, "CRPIX2") - float(dy)
    return out


def footprint(header: fits.Header | None, shape: tuple[int, int] | None) -> list[list[float]] | None:
    if header is None or shape is None:
        return None
    return header_footprint(header, shape)


def fits_cube(path: Path, hdu: int = 0) -> tuple[np.ndarray, fits.Header]:
    """``(pixels (H, W, C), header)`` of an image or of a stack of planes."""
    data, header = fits_values.read_image(str(path), hdu)
    if data.ndim == 3:
        data = np.moveaxis(data, 0, -1)
    elif data.ndim == 2:
        data = data[..., None]
    return np.ascontiguousarray(data), header


def grid_footprint(wcs: Any, shape: Sequence[int]) -> list[list[float]]:
    """The four sky corners ``[[ra, dec], …]`` of a pixel grid's outer edges."""
    height, width = int(shape[0]), int(shape[1])
    xs = np.asarray([-0.5, width - 0.5, width - 0.5, -0.5])
    ys = np.asarray([-0.5, -0.5, height - 0.5, height - 0.5])
    ra, dec = wcs.celestial.pixel_to_world_values(xs, ys)
    return [[round(float(r) % 360.0, 8), round(float(d), 8)] for r, d in zip(ra, dec, strict=True)]


def header_footprint(header: Any, shape: Sequence[int] | None = None) -> list[list[float]] | None:
    """:func:`grid_footprint` of a FITS header (``NAXIS1/2`` when no shape)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(header).celestial
        if not wcs.has_celestial:
            return None
        if shape is None:
            shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
        return grid_footprint(wcs, shape)
    except Exception:  # noqa: BLE001 - archive headers vary
        return None
