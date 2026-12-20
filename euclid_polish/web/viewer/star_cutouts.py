"""``cutouts``: real Euclid stars that are valid in all four bands."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from euclid_polish.web.helpers.status import (
    _cached_valid_4band_star_objects,
    _cached_valid_4band_stars,
    _ensure_local_star_cutout,
)
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, finite_float, robust_display_scale
from euclid_polish.web.viewer.headers import as_image_hdu, unit_from_header


def _meta(params: dict[str, str]) -> dict[str, Any]:
    # The synchronised FASRC-mirror catalogue only (no SSH; works offline).
    _size, stars = _cached_valid_4band_star_objects()
    objects = []
    for star in stars:
        ra, dec = finite_float(star.ra), finite_float(star.dec)
        mag = finite_float(star.magnitude)
        objects.append({
            "id": str(int(star.id)),
            "label": f"star {int(star.id)}" + (f" · VIS {mag:.2f}" if mag is not None else ""),
            **({"ra": ra, "dec": dec} if ra is not None and dec is not None else {}),
            **({"mag": round(mag, 4)} if mag is not None else {}),
        })
    return {
        "count": len(objects),
        # Archive cutouts are ADU/s (MAGZERO in the header): served in
        # electrons over each band's stack, like every other collection.
        "tiers": [{"key": "real", "label": "Euclid", "unit": "e-"}],
        "default_tier": "real",
        "band_names": list(BAND_NAMES),
        "objects": objects,
    }


def _read_fits_plane(path: str) -> tuple[np.ndarray, fits.Header]:
    """The first 2-D image plane of a FITS file and its HDU's header."""
    with fits.open(path, memmap=False) as hdul:
        for raw_hdu in hdul:
            hdu = as_image_hdu(raw_hdu)
            if hdu is not None and hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, dtype=np.float32), hdu.header.copy()
    raise ViewerError(415, "no 2-D plane in FITS")


def _magzero_electron_factor(header: Mapping[str, Any], band: str) -> float | None:
    """e⁻ (over ``band``'s stack) per ADU/s of an archive cutout: its
    ``MAGZERO`` card; None when the card is missing or not a number."""
    try:
        magzero = float(cast(str | float, header.get("MAGZERO")))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(magzero):
        return None
    return adu_per_s_to_electrons_factor(magzero, Config.get_band(band))


def _cube(index: int, tier: str, params: dict[str, str]):
    size, ids = _cached_valid_4band_stars()
    if not ids or size is None:
        raise ViewerError(404, "no valid-in-4-bands stars in the synchronised catalogue")
    if index < 0 or index >= len(ids):
        raise ViewerError(404, "index out of range")
    sid = ids[index]
    planes: list[np.ndarray] = []
    factors: list[float | None] = []
    vis_header = None
    for band in BAND_NAMES:
        path = _ensure_local_star_cutout(band, sid, size)
        if not path:
            raise ViewerError(404, f"{band} cutout unavailable")
        plane, header = _read_fits_plane(path)
        vis_header = vis_header if vis_header is not None else header
        planes.append(plane)
        factors.append(_magzero_electron_factor(header, band))
    shapes = {p.shape for p in planes}
    if len(shapes) != 1:
        raise ViewerError(415, f"band cutouts disagree in shape: {shapes}")
    label = f"star {sid} · {size}px"
    if all(f is not None for f in factors):
        # ADU/s → electrons over each band's stack (MAGZERO): the console's
        # absolute e⁻ transfer shows the star as it shows every other image.
        cube = np.stack([p * np.float32(f) for p, f in zip(planes, factors, strict=True)], axis=-1)
        unit, label = "e-", f"{label} · e- via MAGZERO"
    else:
        cube = np.stack(planes, axis=-1)
        unit = unit_from_header(vis_header, default="ADU/s")
    info: dict[str, Any] = {
        "label": label,
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
        # Every band is cut on the VIS grid, so the VIS WCS holds for all.
        "wcs": celestial_wcs_keywords(vis_header),
        "unit": unit,
    }
    if unit != "e-":
        # A cutout without MAGZERO: native values, the robust bright end at white.
        info["display_scale"] = robust_display_scale(cube)
    return cube, info


COLLECTION = Collection("cutouts", _meta, _cube)
