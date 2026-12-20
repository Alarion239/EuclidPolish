"""What the header of a FITS image says about its grid, unit and position on the sky."""

from __future__ import annotations

import math
import os
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.image.wcs_keywords import celestial_wcs_keywords


def as_image_hdu(
    hdu: object,
) -> fits.PrimaryHDU | fits.ImageHDU | fits.CompImageHDU | None:
    """Narrow one heterogeneous HDUList member to an image HDU."""
    if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
        return hdu
    return None


def world_centre(keywords: Mapping[str, Any] | None, height: int,
                  width: int) -> tuple[float, float] | None:
    """``(ra, dec)`` of an image's centre under ``keywords``."""
    if keywords is None:
        return None
    try:
        wcs = WCS(fits.Header(dict(keywords)))
        ra, dec = wcs.pixel_to_world_values((width - 1) / 2.0, (height - 1) / 2.0)
    except Exception:  # noqa: BLE001
        return None
    ra, dec = float(ra) % 360.0, float(dec)
    return (ra, dec) if math.isfinite(ra) and math.isfinite(dec) else None


UNIT_ALIASES = {
    "electron": "e-", "electrons": "e-", "e-": "e-", "e": "e-",
    "electron/pixel": "e-", "electrons/pixel": "e-", "e-/pixel": "e-",
    "mjy/sr": "MJy/sr", "mjysr-1": "MJy/sr", "mjy.sr-1": "MJy/sr",
    "adu/s": "ADU/s", "adu/sec": "ADU/s", "count/s": "ADU/s", "counts/s": "ADU/s",
}


def unit_from_header(header: Mapping[str, Any] | None, default: str = "arb") -> str:
    """The viewer unit of a FITS ``BUNIT`` (``e-``, ``MJy/sr``, ``ADU/s``)."""
    raw = "".join(str((header or {}).get("BUNIT") or "").strip().lower().split())
    return UNIT_ALIASES.get(raw, default)


_HEADER_CACHE: OrderedDict[tuple[str, int, int], fits.Header | None] = OrderedDict()
_HEADER_CACHE_MAX = 256


def _fits_header(path: str | os.PathLike[str], hdu: int = 0) -> fits.Header | None:
    """One HDU's header without reading pixels (cached by path + mtime)."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (os.fspath(path), int(stat.st_mtime_ns), int(hdu))
    if key in _HEADER_CACHE:
        _HEADER_CACHE.move_to_end(key)
        return _HEADER_CACHE[key]
    try:
        header: fits.Header | None = fits.getheader(path, hdu)
    except (OSError, IndexError, KeyError):
        header = None
    _HEADER_CACHE[key] = header
    if len(_HEADER_CACHE) > _HEADER_CACHE_MAX:
        _HEADER_CACHE.popitem(last=False)
    return header


_FILE_WCS_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any] | None] = OrderedDict()


def file_wcs(path: str | os.PathLike[str], hdu: int = 0) -> dict[str, Any] | None:
    """Compact WCS of one FITS HDU (cached by path + mtime; ``None`` if none)."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (os.fspath(path), int(stat.st_mtime_ns), int(hdu))
    if key not in _FILE_WCS_CACHE:
        _FILE_WCS_CACHE[key] = celestial_wcs_keywords(_fits_header(path, hdu))
        if len(_FILE_WCS_CACHE) > _HEADER_CACHE_MAX:
            _FILE_WCS_CACHE.popitem(last=False)
    else:
        _FILE_WCS_CACHE.move_to_end(key)
    keywords = _FILE_WCS_CACHE[key]
    return dict(keywords) if keywords is not None else None


def image_unit(path: str, default: str = "arb") -> str:
    """Viewer unit of the first HDU carrying a ``BUNIT`` (headers only);
    ``default`` (itself normalised, e.g. a manifest's ``"MJy/sr"``) else."""
    fallback = UNIT_ALIASES.get("".join(default.lower().split()), default)
    try:
        with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
            for hdu in hdul:
                if hdu.header.get("BUNIT"):
                    return unit_from_header(hdu.header, default=fallback)
    except OSError:
        pass
    return fallback


def pixscale_of(header: Any, default: float) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            matrix = WCS(header).celestial.pixel_scale_matrix
        return float(math.sqrt(abs(np.linalg.det(matrix))) * 3600.0)
    except Exception:  # noqa: BLE001 - heterogeneous headers
        return default
