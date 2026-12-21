"""The same square of sky in every tier of an object.

The center of a selection is a point of one tier. Where the tiers have a celestial WCS the point goes through
the sky to the other tiers, as the lens of the viewer does; without one, it is the same fraction of each
image. Pixel ``i`` covers ``[i, i + 1)`` here, so the center of a pixel of a WCS (0-based) is at ``i + 0.5``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish_lab.image import wcs_keywords
from euclid_polish_lab.web.saved_results.bundles import ViewerResultError
from euclid_polish_lab.web.saved_results.request import Selection

MAX_CROP_SIDE_PIXELS = 4096
_WCS_TEXT_KEYS = ("CTYPE1", "CTYPE2")
_WCS_NUMBER_KEYS = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")
WCS_KEYS = (*_WCS_TEXT_KEYS, *_WCS_NUMBER_KEYS)


def clean_wcs(raw: object) -> dict[str, Any] | None:
    """The WCS keywords of a tier, None when one is missing or makes no sense."""
    if not isinstance(raw, Mapping):
        return None
    text = {key: value for key in _WCS_TEXT_KEYS if isinstance(value := raw.get(key), str) and value.strip()}
    numbers = {key: float(value) for key in _WCS_NUMBER_KEYS
               if isinstance(value := raw.get(key), (int, float)) and not isinstance(value, bool)
               and math.isfinite(value)}
    if len(text) < len(_WCS_TEXT_KEYS) or len(numbers) < len(_WCS_NUMBER_KEYS):
        return None
    if numbers["CD1_1"] * numbers["CD2_2"] - numbers["CD1_2"] * numbers["CD2_1"] == 0.0:
        return None
    return text | numbers


@dataclass(frozen=True)
class SourceTier:
    """One tier of an object, as the viewer shows it."""

    source_tier: str
    logical: str
    cube: np.ndarray
    bands: list[str]
    pixel_scale: float
    label: str
    asinh: float
    display_scale: float | None
    direct_rgb: bool
    transfer_group: str
    wcs: dict[str, Any] | None
    #: The model that made this SR, where the tier's key does not name it (``production``).
    model_spec: str | None = None

    def sky(self) -> WCS | None:
        if self.wcs is None:
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wcs = WCS(fits.Header(self.wcs)).celestial
        except Exception:  # noqa: BLE001 - keywords that astropy refuses
            return None
        return wcs if wcs.naxis == 2 and wcs.has_celestial else None


@dataclass(frozen=True)
class Bounds:
    """The pixels of a square crop, and its side on the sky."""

    x0: int
    x1: int
    y0: int
    y1: int
    side_pixels: int
    actual_angular_side_arcsec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def crop(self, cube: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(cube[self.y0:self.y1, self.x0:self.x1, :], dtype=np.float32)

    def wcs(self, keywords: dict[str, Any] | None) -> dict[str, Any] | None:
        """The WCS of the crop, from that of the image."""
        return wcs_keywords.shifted_wcs_keywords(keywords, dx=self.x0, dy=self.y0) if keywords else None


def _center_of(tier: SourceTier, selection: Selection) -> tuple[float, float]:
    """The center of the selection as a fraction of this tier."""
    height, width = tier.cube.shape[:2]
    return selection.u * width, selection.v * height


def _bounds(tier: SourceTier, selection: Selection, center: tuple[float, float]) -> Bounds:
    height, width, _channels = tier.cube.shape
    if height <= 0 or width <= 0:
        raise ViewerResultError(415, "cube has an empty spatial axis")
    if selection.mode == "angular":
        side = round(selection.side / tier.pixel_scale)
    else:
        side = round(selection.side * min(height, width))
    if side < 1:
        raise ViewerResultError(400, "selection is smaller than one source pixel")
    if side > min(height, width):
        raise ViewerResultError(400, "selection is larger than one or more source cubes")
    if side > MAX_CROP_SIDE_PIXELS:
        raise ViewerResultError(413, "selection crop is too large")
    center_x, center_y = center
    if not (math.isfinite(center_x) and math.isfinite(center_y)):
        raise ViewerResultError(422, "the selection centre is not on every tier's sky")
    # The inner rounding removes the noise of the trip through the sky, so that an exact half never flips.
    x0 = round(round(center_x - side / 2.0, 6))
    y0 = round(round(center_y - side / 2.0, 6))
    if x0 < 0 or y0 < 0 or x0 + side > width or y0 + side > height:
        raise ViewerResultError(
            422, "selection center cannot support the requested matched crop in every tier")
    return Bounds(x0, x0 + side, y0, y0 + side, side, side * tier.pixel_scale)


def _anchor(tiers: Sequence[SourceTier], skies: Sequence[WCS | None], selection: Selection) -> int | None:
    """Which tier the center is a point of: the one the selection names, else the first one with a WCS.
    None when that tier has no WCS, so that the center cannot go through the sky."""
    for index, (tier, sky) in enumerate(zip(tiers, skies, strict=True)):
        if selection.source_tier is None:
            if sky is not None:
                return index
        elif tier.source_tier.lower() == selection.source_tier.lower():
            return index if sky is not None else None
    return None


def matched_bounds(tiers: Sequence[SourceTier],
                   selection: Selection) -> tuple[list[Bounds], dict[str, float] | None]:
    """``(bounds in every tier, {ra, dec} of the center in degrees)``; the center is None without a WCS."""
    skies = [tier.sky() for tier in tiers]
    centers = [_center_of(tier, selection) for tier in tiers]
    sky_center = None
    anchor = _anchor(tiers, skies, selection)
    anchor_sky = None if anchor is None else skies[anchor]
    if anchor is not None and anchor_sky is not None:
        x, y = centers[anchor]
        ra, dec = (float(value) for value in anchor_sky.pixel_to_world_values(x - 0.5, y - 0.5))
        if math.isfinite(ra) and math.isfinite(dec):
            sky_center = {"ra": ra % 360.0, "dec": dec}
            for index, sky in enumerate(skies):
                if sky is not None and index != anchor:
                    px, py = sky.world_to_pixel_values(ra, dec)
                    centers[index] = (float(px) + 0.5, float(py) + 0.5)
    bounds = [_bounds(tier, selection, center) for tier, center in zip(tiers, centers, strict=True)]
    return bounds, sky_center
