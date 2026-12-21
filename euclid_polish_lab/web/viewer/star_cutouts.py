"""``cutouts``: real Euclid stars that are valid in all four bands."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.io import fits_values
from euclid_polish.io.tolerant import finite
from euclid_polish_lab.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish_lab.web.helpers.star_mirror import (
    four_band_star_objects,
    four_band_stars,
    local_star_cutout,
)
from euclid_polish_lab.web.remote import SSHError
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish_lab.web.viewer.display import (
    ASINH_KNEE_E,
    BAND_NAMES,
    LR_PIXEL_SCALE,
    robust_display_scale,
)
from euclid_polish_lab.web.viewer.headers import electrons_per_adu_s, unit_from_header


def _meta(_params: Params) -> dict[str, Any]:
    # Reads the synchronized catalog only, so the page works offline.
    _size, stars = four_band_star_objects()
    objects = []
    for star in stars:
        ra, dec, magnitude = finite(star.ra), finite(star.dec), finite(star.magnitude)
        objects.append({
            "id": str(star.id),
            "label": f"star {star.id}" + (f" · VIS {magnitude:.2f}" if magnitude is not None else ""),
            **({"ra": ra, "dec": dec} if ra is not None and dec is not None else {}),
            **({"mag": round(magnitude, 4)} if magnitude is not None else {}),
        })
    return {
        "count": len(objects),
        "tiers": [{"key": "real", "label": "Euclid", "unit": "e-"}],
        "default_tier": "real",
        "band_names": list(BAND_NAMES),
        "objects": objects,
    }


def _read_plane(path: str) -> tuple[np.ndarray, fits.Header]:
    """The first 2-D image of a file and its header."""
    with fits.open(path, memmap=False) as hdul:
        for data, header in fits_values.images(hdul):
            if data.ndim == 2:
                return np.asarray(data, dtype=np.float32), header.copy()
    raise ViewerError(415, "no 2-D plane in FITS")


def _cube(index: int, tier: str, params: Params) -> Served:
    size, star_ids = four_band_stars()
    if not star_ids or size is None:
        raise ViewerError(404, "no valid-in-4-bands stars in the synchronised catalogue")
    star_id = item_at(star_ids, index)
    planes: list[np.ndarray] = []
    band_headers: list[fits.Header] = []
    for band in BAND_NAMES:
        try:
            path = local_star_cutout(band, star_id, size)
        except SSHError as exc:
            raise ViewerError(404, f"the {band} cutout of star {star_id} is missing: {exc}") from exc
        plane, header = _read_plane(path)
        planes.append(plane)
        band_headers.append(header)
    shapes = {plane.shape for plane in planes}
    if len(shapes) != 1:
        raise ViewerError(415, f"band cutouts disagree in shape: {shapes}")
    factors = [electrons_per_adu_s(header, band)
               for header, band in zip(band_headers, BAND_NAMES, strict=True)]
    in_electrons = [plane * np.float32(factor) for plane, factor in zip(planes, factors, strict=True)
                    if factor is not None]
    info: dict[str, Any] = {
        "label": f"star {star_id} · {size}px",
        "asinh": ASINH_KNEE_E,
        "pixscale": LR_PIXEL_SCALE,
        # Every band is cut on the VIS grid.
        "wcs": celestial_wcs_keywords(band_headers[0]),
    }
    if len(in_electrons) == len(planes):
        info |= {"label": f"{info['label']} · e- via MAGZERO", "unit": "e-"}
        return np.stack(in_electrons, axis=-1), info
    cube = np.stack(planes, axis=-1)
    unit = unit_from_header(band_headers[0], default="ADU/s")
    info["unit"] = unit
    if unit != "e-":
        info["display_scale"] = robust_display_scale(cube)
    return cube, info


COLLECTION = Collection("cutouts", _meta, _cube, real_sky=True, saved_params=frozenset())
