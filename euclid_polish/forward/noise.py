"""Noise models for :class:`~euclid_polish.forward.ForwardModel`.

* :class:`NoNoise`
* :class:`GaussianNoise`: one scatter per band, whatever the light.
* :class:`PoissonGaussianNoise`: photon, dark and read noise, from the numbers of each band.
* :class:`MosaicNoise`: the measured noise of Euclid's mosaics, whose pixels are correlated.

Subclass :class:`NoiseModel` for anything else.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.instrument import Band, Instrument
from euclid_polish.sky.observation.field_variations import DepthVariation
from euclid_polish.sky.observation.noise import MosaicNoise, NoiseTextureJitter, apply_band_noise
from euclid_polish.sky.observation.parts import NoiseModel

__all__ = [
    "DepthVariation",
    "GaussianNoise",
    "MosaicNoise",
    "NoNoise",
    "NoiseModel",
    "NoiseTextureJitter",
    "PoissonGaussianNoise",
]


@dataclass(frozen=True)
class NoNoise(NoiseModel):
    """Leave the image as it is."""

    def apply(self, signal_e: np.ndarray, band: Band, state: Any, rng: np.random.Generator) -> np.ndarray:
        """Return the signal unchanged."""
        return signal_e


@dataclass(frozen=True)
class GaussianNoise(NoiseModel):
    """Gaussian noise, independent from pixel to pixel and blind to the sources.

    Parameters
    ----------
    sigma_e : float or dict of str to float
        Standard deviation in electrons per LR pixel: one for all bands, or one for every band.

    Examples
    --------
    >>> GaussianNoise(sigma_e=30.0)
    GaussianNoise(sigma_e=30.0)
    >>> GaussianNoise(sigma_e={"VIS": 30.0, "Y_E": 9.0, "J_E": 10.0, "H_E": 10.0})  # doctest: +SKIP
    """

    sigma_e: float | Mapping[str, float]

    def __post_init__(self) -> None:
        named = self.sigma_e if isinstance(self.sigma_e, Mapping) else {"all bands": self.sigma_e}
        for name, sigma in named.items():
            if not (math.isfinite(sigma) and sigma >= 0.0):
                raise ValueError(f"sigma_e must be finite and at least 0, got {sigma!r} for {name}")

    def draw(self, shape: tuple[int, int], instrument: Instrument, rng: np.random.Generator) -> None:
        """Check that every band has its sigma. Nothing is drawn."""
        if isinstance(self.sigma_e, Mapping) and set(self.sigma_e) != set(instrument.band_names):
            raise ValueError(f"sigma_e has the bands {list(self.sigma_e)}, but {instrument.name} has "
                             f"{list(instrument.band_names)}")

    def apply(self, signal_e: np.ndarray, band: Band, state: Any, rng: np.random.Generator) -> np.ndarray:
        """Return the signal plus white noise."""
        sigma = self.sigma_e[band.name] if isinstance(self.sigma_e, Mapping) else self.sigma_e
        return signal_e + sigma * rng.standard_normal(signal_e.shape)


@dataclass(frozen=True)
class PoissonGaussianNoise(NoiseModel):
    """Photon noise of sources, sky and dark current, plus read noise, for a plain stack of exposures.

    Sky brightness, dark current, read noise, exposure time and number of exposures come from each
    :class:`~euclid_polish.instrument.Band`. All count per LR pixel, and pixels are independent: a detector
    pixel is taken to be a delivered pixel. The mean level of sky and dark is subtracted. For mosaics of
    resampled exposures use :class:`MosaicNoise`.
    """

    def apply(self, signal_e: np.ndarray, band: Band, state: Any, rng: np.random.Generator) -> np.ndarray:
        """Return one band with detector noise."""
        return apply_band_noise(signal_e, band, rng)
