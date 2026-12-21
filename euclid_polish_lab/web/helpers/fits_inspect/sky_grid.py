"""Where the pixels of an image lie on the sky."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.io.tolerant import finite


def celestial_wcs(header: fits.Header, shape2d: tuple[int, int],
                  primary: fits.Header | None = None) -> tuple[WCS | None, bool]:
    """``(celestial WCS, constructed)`` of an image HDU, or ``(None, False)``.

    A header without a celestial WCS whose primary carries ``RA``/``DEC`` and
    a ``PIXSCALE`` (own or the primary's) gets a north-up TAN centered on the
    grid (``constructed=True``; the poster FITS convention).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            wcs = WCS(header).celestial
            if (wcs.has_celestial and wcs.naxis == 2 and all(str(axis) for axis in wcs.wcs.ctype)
                    and np.all(np.isfinite(wcs.pixel_scale_matrix))):
                return wcs, False
        except Exception:  # noqa: BLE001 - archive headers fail in many ways; the cards below can still do
            pass
        built = _north_up(header, shape2d, primary or fits.Header())
    return built, built is not None


def _north_up(header: fits.Header, shape2d: tuple[int, int], primary: fits.Header) -> WCS | None:
    """The grid of an image known only by its center and pixel scale."""
    ra = finite(primary.get("RA", header.get("RA")))
    dec = finite(primary.get("DEC", header.get("DEC")))
    scale = finite(header.get("PIXSCALE") or primary.get("PIXSCALE"))
    if ra is None or dec is None or scale is None or scale <= 0:
        return None
    rows, columns = shape2d
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.crpix = [(columns + 1) / 2.0, (rows + 1) / 2.0]
    wcs.wcs.cd = np.array([[-scale / 3600.0, 0.0], [0.0, scale / 3600.0]])
    return wcs


def binned_wcs(wcs: WCS | None, factor: int, offset: float) -> WCS | None:
    """The WCS of a grid whose pixel ``j`` is centered on source pixel
    ``factor·j + offset`` (0-based): ``CRPIX → (CRPIX − 1 − offset)/factor + 1``,
    pixel matrix ×``factor``."""
    if wcs is None or (factor == 1 and offset == 0):
        return wcs
    out = wcs.deepcopy()
    out.wcs.crpix = (np.asarray(out.wcs.crpix, dtype=np.float64) - 1.0 - offset) / factor + 1.0
    if out.wcs.has_cd():
        out.wcs.cd = np.asarray(out.wcs.cd, dtype=np.float64) * factor
    else:
        out.wcs.cdelt = np.asarray(out.wcs.cdelt, dtype=np.float64) * factor
    out.wcs.set()
    return out


def wcs_summary(wcs: WCS, ny: int, nx: int, constructed: bool) -> dict[str, Any] | None:
    """Center, scale, extent and footprint of an ``ny × nx`` grid."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ra, dec = wcs.pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0)
            cx = [-0.5, nx - 0.5, nx - 0.5, -0.5]
            cy = [-0.5, -0.5, ny - 0.5, ny - 0.5]
            cra, cdec = wcs.pixel_to_world_values(cx, cy)
            matrix = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)
        except Exception:  # noqa: BLE001 - a WCS that does not solve has no summary
            return None
    scale = math.sqrt(abs(float(np.linalg.det(matrix)))) * 3600.0
    center_ra, center_dec = float(ra) % 360.0, float(dec)
    if not (math.isfinite(center_ra) and math.isfinite(center_dec) and math.isfinite(scale) and scale > 0):
        return None
    pairs = zip(np.atleast_1d(cra), np.atleast_1d(cdec), strict=False)
    corners = [[float(a) % 360.0, float(d)] for a, d in pairs
               if math.isfinite(float(a)) and math.isfinite(float(d))]
    return {
        "ctype": [str(c) for c in wcs.wcs.ctype],
        "ra": center_ra, "dec": center_dec,
        "pixscale_arcsec": scale,
        "width_arcsec": nx * scale, "height_arcsec": ny * scale,
        "fov_deg": max(nx, ny) * scale / 3600.0,
        "corners": corners,
        "constructed": bool(constructed),
    }
