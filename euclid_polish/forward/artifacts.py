"""Artifacts for the forward models.

* :class:`CosmicRays`: charge along short tracks.
* :class:`HotPixels`: single pixels with extra charge.
* :class:`BlankRegions`: rectangles without data.
* :class:`SaturationMask`: no data where the light passes a level.

They are applied in list order, after the noise. Pixels without data are exactly 0, as in the mosaics, so the
ones that add charge belong before the ones that remove data. Subclass :class:`Artifact` for anything else.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from euclid_polish.sky.observation.artifacts import (
    ArtifactConfig,
    CosmicRayHits,
    deposit_cosmic_rays,
    draw_cosmic_rays,
    draw_hot_pixels,
)
from euclid_polish.sky.observation.parts import Artifact, SceneContext

__all__ = [
    "Artifact",
    "BlankRegions",
    "CosmicRays",
    "HotPixels",
    "SaturationMask",
    "SceneContext",
]


def _check_positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


@dataclass(frozen=True)
class CosmicRays(Artifact):
    """Cosmic rays: straight tracks of charge, independent in every band.

    Parameters
    ----------
    rate : float
        Expected hits per LR pixel in each band. 1e-4 gives 6.5 hits on 256 x 256 pixels.
    charge_e : float, optional
        Mean charge of a hit in electrons, spread along its track. Charges are exponential.
    length_pix : float, optional
        Mean of the exponential law of track lengths in LR pixels. Tracks have 1 to 25 pixels.
    prob : float, optional
        Probability that a scene has cosmic rays at all.
    """

    rate: float
    charge_e: float = ArtifactConfig.cr_charge_median_e
    length_pix: float = ArtifactConfig.cr_track_length_mean
    prob: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.rate) and self.rate >= 0.0):
            raise ValueError(f"rate must be finite and at least 0 hits per pixel, got {self.rate!r}")
        _check_positive("charge_e", self.charge_e)
        _check_positive("length_pix", self.length_pix)

    def draw(self, context: SceneContext, rng: np.random.Generator) -> list[CosmicRayHits]:
        """Draw the hits of every band."""
        height, width, bands = context.lr.shape
        return [
            draw_cosmic_rays((height, width), self.rate * height * width, rng, charge_mean_e=self.charge_e,
                             length_mean=self.length_pix, length_max=ArtifactConfig.cr_max_track_length)
            for _ in range(bands)
        ]

    def apply(self, lr: np.ndarray, drawn: list[CosmicRayHits]) -> np.ndarray:
        """Add the charge of the hits."""
        for k, hits in enumerate(drawn):
            lr[..., k] = deposit_cosmic_rays(lr[..., k], hits)
        return lr


@dataclass(frozen=True)
class HotPixels(Artifact):
    """Single pixels with extra charge, at new places in every scene and band.

    Parameters
    ----------
    fraction : float
        Share of the pixels that are hot.
    charge_e : float, optional
        Mean extra charge in electrons. Charges are exponential.
    prob : float, optional
        Probability that a scene has hot pixels at all.
    """

    fraction: float
    charge_e: float = ArtifactConfig.hot_pixel_charge_mean_e
    prob: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {self.fraction!r}")
        _check_positive("charge_e", self.charge_e)

    def draw(self, context: SceneContext, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw the mask of hot pixels, shape ``(H, W, C)``, and their charges."""
        return draw_hot_pixels(context.lr.shape, self.fraction, self.charge_e, rng)

    def apply(self, lr: np.ndarray, drawn: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Add the charges."""
        mask, charge_e = drawn
        lr[mask] += charge_e.astype(lr.dtype)
        return lr


@dataclass(frozen=True)
class BlankRegions(Artifact):
    """Rectangles without data, the same in all bands.

    Parameters
    ----------
    count : float, optional
        Expected number per scene. The number is Poisson.
    side_pix : tuple of int, optional
        Shortest and longest side in LR pixels. Both sides are drawn uniformly.
    prob : float, optional
        Probability that a scene can have blank regions at all.
    """

    count: float = 1.0
    side_pix: tuple[int, int] = (4, 32)
    prob: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.count) and self.count >= 0.0):
            raise ValueError(f"count must be finite and at least 0, got {self.count!r}")
        shortest, longest = self.side_pix
        if not 1 <= shortest <= longest:
            raise ValueError(f"side_pix must satisfy 1 <= shortest <= longest, got {self.side_pix!r}")

    def draw(self, context: SceneContext, rng: np.random.Generator) -> np.ndarray:
        """Draw the blank pixels, a mask of shape ``(H, W)``."""
        height, width = context.lr.shape[:2]
        mask = np.zeros((height, width), bool)
        for _ in range(int(rng.poisson(self.count))):
            side_y, side_x = rng.integers(self.side_pix[0], self.side_pix[1] + 1, size=2)
            # Corners may lie outside, so that the edge is blanked as often as the middle.
            top = int(rng.integers(1 - side_y, height))
            left = int(rng.integers(1 - side_x, width))
            mask[max(top, 0):top + side_y, max(left, 0):left + side_x] = True
        return mask

    def apply(self, lr: np.ndarray, drawn: np.ndarray) -> np.ndarray:
        """Set the blank pixels to 0."""
        lr[drawn] = 0.0
        return lr


@dataclass(frozen=True)
class SaturationMask(Artifact):
    """No data where the light of the scene passes a level. Noise and other artifacts do not count.

    Parameters
    ----------
    level_e : float or dict of str to float
        Electrons per LR pixel over the whole stack: one for all bands, or one for every band.
    prob : float, optional
        Probability that a scene is masked.
    """

    level_e: float | Mapping[str, float]
    prob: float = 1.0

    def __post_init__(self) -> None:
        named = self.level_e if isinstance(self.level_e, Mapping) else {"level_e": self.level_e}
        for name, level in named.items():
            _check_positive(name, level)

    def draw(self, context: SceneContext, rng: np.random.Generator) -> np.ndarray:
        """Find the saturated pixels, a mask of shape ``(H, W, C)``. Nothing is drawn."""
        names = context.instrument.band_names
        if isinstance(self.level_e, Mapping):
            if set(self.level_e) != set(names):
                raise ValueError(f"level_e has the bands {list(self.level_e)}, but "
                                 f"{context.instrument.name} has {list(names)}")
            return context.signal >= np.array([self.level_e[name] for name in names])
        return context.signal >= self.level_e

    def apply(self, lr: np.ndarray, drawn: np.ndarray) -> np.ndarray:
        """Set the saturated pixels to 0."""
        lr[drawn] = 0.0
        return lr
