"""Celestial WCS as a small dictionary of FITS keywords.

The form travels as JSON and is written back to a FITS header unchanged:
``CTYPE``, ``CRVAL`` and ``CRPIX`` of both axes and the CD matrix.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
from astropy.wcs import WCS


def celestial_wcs_keywords(source: Any) -> dict[str, Any] | None:
    """Compact celestial WCS of a FITS header / astropy ``WCS``, or ``None``.

    Always the CD-matrix form (``CD = PC · CDELT`` when the source uses
    PC/CDELT), FITS 1-based pixel convention, axis 1 = column (x).
    ``None`` when the source has no celestial WCS.
    """
    if source is None:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = source if isinstance(source, WCS) else WCS(source)
            wcs = wcs.celestial
        if not wcs.has_celestial or wcs.naxis != 2:
            return None
        matrix = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)
        ctype = [str(value) for value in wcs.wcs.ctype]
        if not all(ctype) or not np.all(np.isfinite(matrix)):
            return None
        return {
            "CTYPE1": ctype[0], "CTYPE2": ctype[1],
            "CRVAL1": float(wcs.wcs.crval[0]), "CRVAL2": float(wcs.wcs.crval[1]),
            "CRPIX1": float(wcs.wcs.crpix[0]), "CRPIX2": float(wcs.wcs.crpix[1]),
            "CD1_1": float(matrix[0, 0]), "CD1_2": float(matrix[0, 1]),
            "CD2_1": float(matrix[1, 0]), "CD2_2": float(matrix[1, 1]),
        }
    except Exception:  # noqa: BLE001 - heterogeneous archive headers
        return None


def shifted_wcs_keywords(keywords: Mapping[str, Any] | None, *,
                         dx: float, dy: float) -> dict[str, Any] | None:
    """WCS of a crop whose pixel (0, 0) is source pixel ``(dx, dy)`` (0-based)."""
    if keywords is None:
        return None
    out = dict(keywords)
    out["CRPIX1"] = float(out["CRPIX1"]) - float(dx)
    out["CRPIX2"] = float(out["CRPIX2"]) - float(dy)
    return out


def scaled_wcs_keywords(keywords: Mapping[str, Any] | None,
                        factor: int) -> dict[str, Any] | None:
    """WCS of a grid ``factor``× finer on the same footprint (SR = 2).

    ``CRPIX → factor·CRPIX − (factor − 1)/2`` and ``CD /= factor``: the
    ``factor²`` fine pixels exactly subdivide each coarse pixel (the
    pixel-shuffle geometry), matching
    :func:`euclid_polish.training.inference.scaled_wcs_header`.
    """
    if keywords is None:
        return None
    out = dict(keywords)
    offset = (factor - 1) / 2.0
    for key in ("CRPIX1", "CRPIX2"):
        out[key] = float(out[key]) * factor - offset
    for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        out[key] = float(out[key]) / factor
    return out


__all__ = ["celestial_wcs_keywords", "scaled_wcs_keywords", "shifted_wcs_keywords"]
