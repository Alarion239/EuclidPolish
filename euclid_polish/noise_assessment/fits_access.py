"""Typed access to FITS images and sky coordinates.

astropy returns unions from HDU lists, headers and coordinate transformations. Each function here returns one
type, and its error names the content that has another one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def image_hdu(hdus: fits.HDUList, name: str) -> fits.PrimaryHDU | fits.ImageHDU | fits.CompImageHDU:
    """The image extension ``name``."""
    hdu: Any = hdus[name]
    if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
        raise ValueError(f"FITS extension {name} is not an image")
    return hdu


def first_plane(hdus: fits.HDUList) -> Any:
    """The first HDU with a two-dimensional image, or ``None``."""
    images: list[Any] = list(hdus)
    return next((hdu for hdu in images if hdu.data is not None and hdu.data.ndim == 2), None)


def header_int(header: fits.Header, key: str, default: int | None = None) -> int:
    """An integer header card; ``default`` replaces a missing one."""
    value = header[key] if default is None else header.get(key, default)
    if not isinstance(value, int):
        raise ValueError(f"FITS card {key} is not an integer: {value!r}")
    return value


def header_text(header: fits.Header, key: str) -> str:
    """A text header card."""
    value = header[key]
    if not isinstance(value, str):
        raise ValueError(f"FITS card {key} is not text: {value!r}")
    return value


def sky_to_pixel(wcs: WCS, sky: Any) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates of sky positions, as arrays of any shape."""
    x, y = wcs.world_to_pixel(sky)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)
