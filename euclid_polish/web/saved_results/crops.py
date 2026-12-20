"""The same square of sky in every tier of an object."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.web.saved_results.bundles import ViewerResultError

MAX_CROP_SIDE_PIXELS = 4096
MAX_CROP_PIXELS = MAX_CROP_SIDE_PIXELS**2
#: The WCS keywords a tier must carry for sky-matched crops (C6 CD form).
WCS_KEYS = ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
             "CD1_1", "CD1_2", "CD2_1", "CD2_2")


def _crop_bounds(
    shape: tuple[int, int, int],
    pixscale: float,
    selection: Mapping[str, Any],
    center: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Pixel bounds of the square crop. ``center`` is the continuous crop
    centre on this tier (pixel ``i`` spans ``[i, i+1)``); default the
    selection's normalised ``(u, v)`` on this tier's grid."""
    height, width, _channels = shape
    if height <= 0 or width <= 0:
        raise ViewerResultError(415, "cube has an empty spatial axis")
    if selection["mode"] == "angular":
        side_float = float(selection["angular_side_arcsec"]) / pixscale
        side = int(round(side_float))
    else:
        side = int(round(float(selection["relative_side"]) * min(height, width)))
    if side < 1:
        raise ViewerResultError(400, "selection is smaller than one source pixel")
    if side > min(height, width):
        raise ViewerResultError(400, "selection is larger than one or more source cubes")
    if side > MAX_CROP_SIDE_PIXELS or side * side > MAX_CROP_PIXELS:
        raise ViewerResultError(413, "selection crop is too large")

    if center is None:
        center_x = float(selection["u"]) * width
        center_y = float(selection["v"]) * height
    else:
        center_x, center_y = center
    if not (math.isfinite(center_x) and math.isfinite(center_y)):
        raise ViewerResultError(422, "the selection centre is not on every tier's sky")
    # Snap float noise from the WCS round trip so an exact .5 never flips.
    x0 = int(round(round(center_x - side / 2.0, 6)))
    y0 = int(round(round(center_y - side / 2.0, 6)))
    if x0 < 0 or y0 < 0 or x0 + side > width or y0 + side > height:
        raise ViewerResultError(
            422,
            "selection center cannot support the requested matched crop in every tier",
        )
    return {
        "x0": x0,
        "x1": x0 + side,
        "y0": y0,
        "y1": y0 + side,
        "side_pixels": side,
        "actual_angular_side_arcsec": side * pixscale,
    }



def clean_wcs(raw: Any) -> dict[str, Any] | None:
    """A tier's C6 WCS keywords, or None when absent/malformed."""
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in WCS_KEYS:
        value = raw.get(key)
        if key.startswith("CTYPE"):
            if not isinstance(value, str) or not value.strip():
                return None
            out[key] = value
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return None
            out[key] = float(value)
    if out["CD1_1"] * out["CD2_2"] - out["CD1_2"] * out["CD2_1"] == 0.0:
        return None
    return out



def _wcs_object(keywords: Mapping[str, Any]) -> WCS | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(fits.Header(dict(keywords))).celestial
    except Exception:  # noqa: BLE001 - malformed keywords
        return None
    return wcs if wcs.naxis == 2 and wcs.has_celestial else None



def matched_bounds(
    loaded: Sequence[dict[str, Any]], selection: Mapping[str, Any],
) -> dict[str, float] | None:
    """Set ``item["bounds"]`` for every tier, matched on the sky.

    The selection centre is the (u, v) of its source tier (``source_tier``,
    else the first tier with a WCS); it reaches every other tier with a WCS
    through both WCSs (continuous pixel ``x`` ↔ 0-based centre ``x − 0.5``,
    as the viewer's ``mapPoint``). Tiers without a WCS — or every tier when
    the source tier has none — use the normalised (u, v). Returns the sky
    centre ``{ra, dec}`` (deg) or None."""
    for item in loaded:
        item["wcs_object"] = _wcs_object(item["wcs"]) if item.get("wcs") else None
    wanted = str(selection.get("source_tier") or "").lower()
    if wanted:
        anchor = next((item for item in loaded
                       if item["source_tier"].lower() == wanted), None)
        if anchor is not None and anchor["wcs_object"] is None:
            anchor = None
    else:
        anchor = next((item for item in loaded if item["wcs_object"] is not None), None)

    sky: tuple[float, float] | None = None
    if anchor is not None:
        height, width = anchor["cube"].shape[:2]
        fx, fy = float(selection["u"]) * width, float(selection["v"]) * height
        ra, dec = anchor["wcs_object"].pixel_to_world_values(fx - 0.5, fy - 0.5)
        if math.isfinite(float(ra)) and math.isfinite(float(dec)):
            sky = (float(ra), float(dec))

    for item in loaded:
        center = None
        if sky is not None and item is not anchor and item["wcs_object"] is not None:
            px, py = item["wcs_object"].world_to_pixel_values(sky[0], sky[1])
            center = (float(px) + 0.5, float(py) + 0.5)
        item["bounds"] = _crop_bounds(item["cube"].shape, item["pixscale"], selection, center)
    return {"ra": sky[0] % 360.0, "dec": sky[1]} if sky is not None else None

