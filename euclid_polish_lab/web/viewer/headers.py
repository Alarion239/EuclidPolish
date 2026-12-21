"""What the header of a FITS image says about its grid, unit and position on the sky."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.io import fits_values
from euclid_polish.io.tolerant import finite
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from euclid_polish_lab.image.wcs_keywords import celestial_wcs_keywords

_UNIT_NAMES = {
    "electron": "e-", "electrons": "e-", "e-": "e-", "e": "e-",
    "electron/pixel": "e-", "electrons/pixel": "e-", "e-/pixel": "e-",
    "mjy/sr": "MJy/sr", "mjysr-1": "MJy/sr", "mjy.sr-1": "MJy/sr",
    "adu/s": "ADU/s", "adu/sec": "ADU/s", "count/s": "ADU/s", "counts/s": "ADU/s",
}


def unit_name(text: str, default: str) -> str:
    """The viewer's name of a unit (``e-``, ``MJy/sr``, ``ADU/s``), ``default`` for one it does not know."""
    return _UNIT_NAMES.get("".join(text.lower().split()), default)


def unit_from_header(header: fits.Header | Mapping[str, Any] | None, default: str = "arb") -> str:
    """The viewer's name of a header's ``BUNIT``."""
    return unit_name(str((header or {}).get("BUNIT") or ""), default)


def unit_of_file(path: str, default: str = "arb") -> str:
    """The unit of the first image of a file that carries a ``BUNIT``, else ``default`` by its viewer name."""
    fallback = unit_name(default, default)
    try:
        with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
            for hdu in hdul:
                if isinstance(hdu, fits_values.ImageHdu) and hdu.header.get("BUNIT"):
                    return unit_from_header(hdu.header, default=fallback)
    except OSError:
        pass
    return fallback


def electrons_per_adu_s(header: fits.Header, band: str) -> float | None:
    """Electrons over the stack of ``band`` per ADU/s by the ``MAGZERO`` of an archive image, else None."""
    magzero = finite(header.get("MAGZERO"))
    return None if magzero is None else adu_per_s_to_electrons_factor(magzero, Config.get_band(band))


def world_center(keywords: Mapping[str, Any] | None, height: int, width: int) -> tuple[float, float] | None:
    """``(ra, dec)`` of the center of an image with these WCS keywords, None when they place it nowhere."""
    if keywords is None:
        return None
    try:
        wcs = WCS(fits.Header(dict(keywords)))
        ra, dec = wcs.pixel_to_world_values((width - 1) / 2.0, (height - 1) / 2.0)
    except Exception:  # noqa: BLE001 - keywords of unknown files
        return None
    ra, dec = float(ra) % 360.0, float(dec)
    return (ra, dec) if math.isfinite(ra) and math.isfinite(dec) else None


@lru_cache(maxsize=256)
def _wcs_of_version(path: str, mtime_ns: int, hdu: int) -> dict[str, Any] | None:
    """The WCS keywords of one state of a file; ``mtime_ns`` only tells the states apart."""
    try:
        header = fits.getheader(path, hdu)
    except (OSError, IndexError, KeyError):
        return None
    return celestial_wcs_keywords(header)


def file_wcs(path: str | os.PathLike[str], hdu: int = 0) -> dict[str, Any] | None:
    """The WCS keywords of one HDU, read again only when the file changed; None when it has no WCS."""
    try:
        mtime_ns = os.stat(path).st_mtime_ns
    except OSError:
        return None
    keywords = _wcs_of_version(os.fspath(path), mtime_ns, hdu)
    return dict(keywords) if keywords is not None else None


def pixel_scale_of(source: fits.Header | WCS) -> float:
    """The pixel scale (arcsec) of a celestial WCS or of the one in a header, 0 when there is none."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = source if isinstance(source, WCS) else WCS(source)
            if not wcs.has_celestial:
                return 0.0
            matrix = wcs.celestial.pixel_scale_matrix
        return float(math.sqrt(abs(np.linalg.det(matrix))) * 3600.0)
    except Exception:  # noqa: BLE001 - archive headers vary
        return 0.0
