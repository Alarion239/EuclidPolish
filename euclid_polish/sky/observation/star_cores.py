"""Cores of bright stars that an exposure loses, because they are saturated or taken for a cosmic ray."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, label, maximum_filter

from euclid_polish.sky.observation.detector_grid import (
    BAND_BIT,
    BAND_NAMES,
    NISP_BAND_NAMES,
    detector_coordinates,
    detector_side,
    stencil_to_mosaic,
)

# A core is traced from this share of its blanking level, so a source's
# scatter can still lift it over the level.
_CANDIDATE_SHARE = 0.25
_PLUS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _disc(radius: int) -> np.ndarray:
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return (y * y + x * x) <= radius * radius


@dataclass(frozen=True)
class _Exposure:
    """One exposure of a field: where its detector lies, and how it averages mosaic pixels.

    ``held`` is the flat index of the detector pixel that holds each mosaic pixel, ``holds`` how many mosaic
    pixels each detector pixel holds (at least 1).
    """

    shape: tuple[int, int]
    side: int
    theta_deg: float
    offset: np.ndarray
    held: np.ndarray
    holds: np.ndarray

    @classmethod
    def at(cls, shape: tuple[int, int], theta_deg: float, offset: np.ndarray) -> _Exposure:
        side = detector_side(shape)
        u, v = detector_coordinates(shape, side, theta_deg, offset)
        held = (np.clip(np.rint(v).astype(np.intp), 0, side - 1) * side
                + np.clip(np.rint(u).astype(np.intp), 0, side - 1)).ravel()
        return cls(shape, side, theta_deg, offset, held,
                   np.maximum(np.bincount(held, minlength=side * side), 1))

    def averaged(self, plane: np.ndarray) -> np.ndarray:
        """Mean of ``plane`` over the mosaic pixels of every detector pixel."""
        total = np.bincount(self.held, weights=plane.ravel(), minlength=self.side * self.side)
        return (total / self.holds).reshape(self.side, self.side)

    def to_mosaic(self, mask: np.ndarray) -> np.ndarray:
        """Mosaic pixels that a detector mask spoils."""
        return stencil_to_mosaic(mask, self.shape, theta_deg=self.theta_deg, offset=self.offset)


class StarCores:
    """Draws which bright cores every exposure loses, at the levels of one release.

    Parameters
    ----------
    params : mapping
        Block of the release in ``blank_pixel_params.json``.
    """

    def __init__(self, params: Mapping[str, Any]) -> None:
        self._source_sigma = float(params["core_sigma_source"])
        self._exposure_sigma = float(params["core_sigma_exposure"])
        self._saturation_factor = float(params["core_saturation_factor"])
        self._vis_growth = _disc(int(params["vis_core_growth_px"]))
        self._galaxy_level = {band: float(params["extended_level_e"][band]) for band in BAND_NAMES}
        # Half the cores are blank at the level under four exposures: the
        # faintest of four exposure draws sits one sigma below the median.
        # A 0.30" detector pixel averages the star's peak down by
        # ``nisp_detector_peak_share``.
        dim = np.exp(-self._exposure_sigma)
        self._star_level = {
            band: float(params["star_core_level_e"][band]) * dim
            * (float(params["nisp_detector_peak_share"]) if band in NISP_BAND_NAMES else 1.0)
            for band in BAND_NAMES
        }

    def exposure_bits(
        self,
        trigger: np.ndarray,
        star_trigger: np.ndarray | None,
        n_exposures: int,
        rng: np.random.Generator,
        *,
        theta_deg: float,
    ) -> list[np.ndarray]:
        """Draw where bright cores are invalid in every exposure.

        See :meth:`~euclid_polish.sky.observation.blank_pixels.BlankPixelModel.core_exposure_bits`.
        """
        trigger = np.asarray(trigger, dtype=np.float32)
        stars = None if star_trigger is None else np.asarray(star_trigger, dtype=np.float32)
        shape = (trigger.shape[0], trigger.shape[1])
        exposures = [np.zeros(shape, dtype=np.uint8) for _ in range(int(n_exposures))]
        bright = [trigger[..., k] >= min(_CANDIDATE_SHARE * self._star_level[band], self._galaxy_level[band])
                  for k, band in enumerate(BAND_NAMES)]
        candidate = np.logical_or.reduce(bright)
        if not candidate.any():
            return exposures
        sources, count = label(candidate)
        source_scatter = np.exp(rng.normal(0.0, self._source_sigma, count + 1))
        for bits in exposures:
            exposure_scatter = np.exp(rng.normal(0.0, self._exposure_sigma, count + 1))
            scatter = (source_scatter * exposure_scatter)[sources].astype(np.float32)
            exposure = _Exposure.at(shape, theta_deg, rng.uniform(-1.0, 1.0, 2))
            for k, band in enumerate(BAND_NAMES):
                if not bright[k].any():
                    continue
                starlight = None if stars is None else stars[..., k]
                invalid = (self._invalid_in_nisp(band, trigger[..., k], starlight, scatter, exposure)
                           if band in NISP_BAND_NAMES
                           else self._invalid_in_vis(band, trigger[..., k], starlight, scatter))
                bits[invalid] |= BAND_BIT[band]
        return exposures

    def _invalid_in_nisp(self, band: str, light: np.ndarray, starlight: np.ndarray | None,
                         scatter: np.ndarray, exposure: _Exposure) -> np.ndarray:
        seen = exposure.averaged(light)
        of_stars = (np.ones(seen.shape, dtype=bool) if starlight is None
                    else exposure.averaged(starlight) >= 0.5 * seen)
        scaled = np.where(of_stars, exposure.averaged(light * scatter), 0.0)
        level = self._star_level[band]
        # The star's peak pixel goes first; its neighbors join it as
        # pixels of their own only once they are truly saturated.
        star = ((scaled >= level) & (scaled >= maximum_filter(scaled, size=3))) | (
            scaled >= self._saturation_factor * level)
        galaxy = ~of_stars & (seen >= self._galaxy_level[band])
        return exposure.to_mosaic(binary_dilation(star, structure=_PLUS) | galaxy)

    def _invalid_in_vis(self, band: str, light: np.ndarray, starlight: np.ndarray | None,
                        scatter: np.ndarray) -> np.ndarray:
        of_stars = np.ones(light.shape, dtype=bool) if starlight is None else starlight >= 0.5 * light
        star = of_stars & (light * scatter >= self._star_level[band])
        return (binary_dilation(star, structure=self._vis_growth)
                | (~of_stars & (light >= self._galaxy_level[band])))
