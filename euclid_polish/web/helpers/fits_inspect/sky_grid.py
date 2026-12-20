"""Where the pixels of an image lie on the sky."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def celestial_wcs(header: fits.Header, shape2d: tuple[int, int],
                  primary: fits.Header | None = None) -> tuple[WCS | None, bool]:
    """``(celestial WCS, constructed)`` of an image HDU, or ``(None, False)``.

    A header without a celestial WCS whose primary carries ``RA``/``DEC`` and
    a ``PIXSCALE`` (own or the primary's) gets a north-up TAN centred on the
    grid (``constructed=True``; the poster FITS convention).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            wcs = WCS(header).celestial
            ctype = [str(c) for c in wcs.wcs.ctype]
            if wcs.has_celestial and wcs.naxis == 2 and all(ctype) and np.all(
                    np.isfinite(wcs.pixel_scale_matrix)):
                return wcs, False
        except Exception:  # noqa: BLE001 - heterogeneous archive headers
            pass
        ra = (primary or {}).get("RA", header.get("RA"))
        dec = (primary or {}).get("DEC", header.get("DEC"))
        scale = header.get("PIXSCALE") or (primary or {}).get("PIXSCALE")
        try:
            ra_f, dec_f, scale_f = float(ra), float(dec), float(scale)
        except (TypeError, ValueError):
            return None, False
        if not all(math.isfinite(v) for v in (ra_f, dec_f, scale_f)) or scale_f <= 0:
            return None, False
        ny, nx = shape2d
        built = WCS(naxis=2)
        built.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        built.wcs.crval = [ra_f, dec_f]
        built.wcs.crpix = [(nx + 1) / 2.0, (ny + 1) / 2.0]
        built.wcs.cd = np.array([[-scale_f / 3600.0, 0.0], [0.0, scale_f / 3600.0]])
        return built, True


def binned_wcs(wcs: WCS | None, factor: int, offset: float) -> WCS | None:
    """The WCS of a grid whose pixel ``j`` is centred on source pixel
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
    """Centre, scale, extent and footprint of an ``ny × nx`` grid."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ra, dec = wcs.pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0)
            cx = [-0.5, nx - 0.5, nx - 0.5, -0.5]
            cy = [-0.5, -0.5, ny - 0.5, ny - 0.5]
            cra, cdec = wcs.pixel_to_world_values(cx, cy)
            matrix = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)
        except Exception:  # noqa: BLE001
            return None
    scale = math.sqrt(abs(float(np.linalg.det(matrix)))) * 3600.0
    ra_f, dec_f = float(ra) % 360.0, float(dec)
    if not (math.isfinite(ra_f) and math.isfinite(dec_f) and math.isfinite(scale) and scale > 0):
        return None
    pairs = zip(np.atleast_1d(cra), np.atleast_1d(cdec), strict=False)
    corners = [[float(a) % 360.0, float(d)] for a, d in pairs
               if math.isfinite(float(a)) and math.isfinite(float(d))]
    return {
        "ctype": [str(c) for c in wcs.wcs.ctype],
        "ra": ra_f, "dec": dec_f,
        "pixscale_arcsec": scale,
        "width_arcsec": nx * scale, "height_arcsec": ny * scale,
        "fov_deg": max(nx, ny) * scale / 3600.0,
        "corners": corners,
        "constructed": bool(constructed),
    }
