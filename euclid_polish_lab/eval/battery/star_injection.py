"""Faint stars of known light added to the synthetic test fields.

The stars of the test records end at VIS 25, eight times brighter than one that a matched filter finds at five
sigma, so the records alone say nothing about the faint ones. As in ``scripts/flux_injection.py``, the network
runs with and without the added sources, and the difference is its response to them alone. The noise of the
field is the same in both runs; the photon noise of an added star is drawn for it.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, correlate
from scipy.signal import fftconvolve

from euclid_polish.config import Config
from euclid_polish.photometry import ab_mag_to_electrons
from euclid_polish.sky.generation.scene_stars import deposit_point, star_band_magnitudes_from_record
from euclid_polish.sky.observation.observation_config import NEAREST_PIXEL
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator
from euclid_polish_lab.eval.battery.flux import segment

SEED = 1322
#: VIS magnitudes of the added stars, drawn uniformly. The records have the brighter ones.
MAGNITUDES = (25.0, 29.0)
#: The grid of positions, LR pixels: distance to the edge, spacing and largest shift of a star from its node.
EDGE, SPACING, SHIFT = 24, 32, 3
#: No detected source and no blank pixel this close to an added star, LR pixels.
CLEAR = 8
#: Half the side of the stamp of the matched filter, LR pixels.
FILTER_HALF = 10


@dataclass(frozen=True)
class AddedStars:
    """The stars added to one field: HR pixels, VIS magnitudes, electrons per band ``(N, C)``."""

    x: np.ndarray
    y: np.ndarray
    mag_vis: np.ndarray
    flux_e: np.ndarray

    def scene(self, shape: tuple[int, ...]) -> np.ndarray:
        """The stars alone on the HR grid, before any smoothing."""
        canvas = np.zeros(shape, np.float32)
        for x, y, fluxes in zip(self.x, self.y, self.flux_e, strict=True):
            deposit_point(canvas, x, y, fluxes.tolist(), positions=NEAREST_PIXEL)
        return canvas


def color_donors(stars: Sequence[dict[str, Any]]) -> np.ndarray:
    """Band magnitude minus VIS magnitude ``(N, C)`` of the fainter half of the recorded stars: the colors
    that the added stars take."""
    magnitudes = np.array([list(star_band_magnitudes_from_record(star).values()) for star in stars])
    if not len(magnitudes):
        return np.zeros((0, len(Config.LR_INPUT_BAND_NAMES)))
    faint = magnitudes[magnitudes[:, 0] >= np.median(magnitudes[:, 0])]
    return faint - faint[:, :1]


def free_nodes(lr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Positions ``(N, 2)`` (y, x) in LR pixels, away from detected sources and blank pixels."""
    found = segment(np.nan_to_num(lr[..., 0]))[0]
    taken = (lr == 0).any(axis=-1) | ~np.isfinite(lr).all(axis=-1)
    if found is not None:
        taken |= found.data > 0
    taken = binary_dilation(taken, structure=np.ones((3, 3), bool), iterations=CLEAR)
    ys, xs = (np.arange(EDGE, side - EDGE, SPACING) for side in lr.shape[:2])
    nodes = np.array([(y, x) for y in ys for x in xs], np.int64).reshape(-1, 2)
    nodes = nodes + rng.integers(-SHIFT, SHIFT + 1, nodes.shape)
    return nodes[~taken[nodes[:, 0], nodes[:, 1]]]


def draw_stars(index: int, lr: np.ndarray, colors: np.ndarray) -> AddedStars:
    """The stars of test field ``index``, the same for every network."""
    rng = np.random.default_rng([SEED, index])
    nodes = free_nodes(lr, rng)
    n = len(nodes)
    y, x = (Config.DEFAULT_REBIN_FACTOR * nodes + rng.integers(0, Config.DEFAULT_REBIN_FACTOR, nodes.shape)).T
    mag_vis = rng.uniform(*MAGNITUDES, n)
    magnitudes = mag_vis[:, None] + colors[rng.integers(0, len(colors), n)]
    flux = np.stack([ab_mag_to_electrons(magnitudes[:, b], Config.get_band(name))
                     for b, name in enumerate(Config.LR_INPUT_BAND_NAMES)], axis=-1)
    return AddedStars(x, y, mag_vis, flux)


def observe(scene: np.ndarray, kernels: Sequence[np.ndarray]) -> np.ndarray:
    """A scene ``(2 H, 2 W, C)`` through the PSF of each band and summed to the LR grid, without noise."""
    light = np.stack([ObservationSimulator.sum_rebin(fftconvolve(scene[..., b], kernel, mode="same"),
                                                     Config.DEFAULT_REBIN_FACTOR)
                      for b, kernel in enumerate(kernels)], axis=-1)
    return np.clip(light, 0.0, None)        # the transform leaves tiny negative values


def add_stars(index: int, lr: np.ndarray, stars: AddedStars, kernels: Sequence[np.ndarray]) -> np.ndarray:
    """The input ``lr`` with the light of ``stars`` and its photon noise. Blank pixels stay blank."""
    h, w, c = lr.shape
    scale = Config.DEFAULT_REBIN_FACTOR
    light = observe(stars.scene((scale * h, scale * w, c)), kernels)
    seen = np.random.default_rng([SEED, index, 1]).poisson(light)
    return np.where(lr == 0, lr, lr + seen).astype(np.float32)


def flux_scatter(lr: np.ndarray, kernels: Sequence[np.ndarray]) -> np.ndarray:
    """The scatter (electrons, per band) of a point-source flux measured on this field with a matched filter.

    It is taken from the pixels of the field, so the correlation of the noise and the faint sources count. A
    star of five times this light is at the detection limit.
    """
    side = 4 * FILTER_HALF + 2
    point = np.zeros((side, side, lr.shape[-1]))
    point[side // 2, side // 2] = 1.0
    stamp = observe(point, kernels)
    out = []
    for b in range(lr.shape[-1]):
        weights = stamp[..., b] / (stamp[..., b] ** 2).sum()
        fluxes = correlate(np.nan_to_num(np.asarray(lr[..., b], np.float64)), weights, mode="constant")
        fluxes = fluxes[np.isfinite(lr[..., b]) & (lr[..., b] != 0)]
        out.append(1.4826 * np.median(np.abs(fluxes - np.median(fluxes))))
    return np.asarray(out)
