"""Rectangular blackout of saturated sources.

Euclid's pipeline does not deliver clipped cores. It masks saturated pixels, and they read 0 in the
mosaic. This module finds the pixels of a simulated observation above the full well of their band and
zeroes a blocky patch around them. Real fields also have bright cores that survived, so the blackout has a
probability, which grows with the peak over the well.

The wells are in :data:`euclid_polish.instrument.STAR_SATURATION_WELL_E`, in electrons of the whole stack
per 0.10 arcsec pixel:

* VIS: blooming starts near 51 kADU per readout at 3.48 e-/ADU (McCracken et al. 2025, Euclid Q1), which
  is 177 480 e-, or 709 920 e- for four exposures. Stars then saturate near VIS 17.8.
* NISP: effective levels measured on star cutouts with ``scripts/measure_star_saturation.py``. The
  physical well of the detector is larger.

The NISP levels hold for stars only. Galaxy nuclei are recorded far above them and lose irregular patches
of their brightest pixels, probably because a star packs its light into one 0.3 arcsec detector pixel. A
source that is mostly galaxy light therefore saturates at :data:`SATURATION_EXTENDED_WELL_FACTOR` times
the well and loses only the pixels above that level.

:mod:`~euclid_polish.sky.observation.blank_pixels` is the newer model of the same effect.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label, maximum, maximum_position

from euclid_polish.config import BandConfig
from euclid_polish.instrument import EUCLID, STAR_SATURATION_WELL_E

# The blackout probability rises in log(peak/well) from the probability just above the well (training's
# ``saturation_mask_prob``) at the first ratio to SATURATION_MASK_PROB_BRIGHT at the second. In 172 real
# archive fields, sources up to ~6x the well are masked ~23% of the time, brighter ones 6 times out of 7.
SATURATION_MASK_PROB_BRIGHT = 0.9
SATURATION_MASK_RAMP_WELL_RATIOS = (5.0, 20.0)
# The wells hold for star cores. Smooth galaxy light is recorded far above them, so a source whose peak is
# less than half starlight saturates at this multiple of the well, and loses only the pixels above it.
# Measured on the mosaic of one bright galaxy nucleus.
SATURATION_EXTENDED_WELL_FACTOR = 5.0


class StarSaturationModel:
    """Full well of every band and the shape of a blackout.

    Parameters
    ----------
    well_e : dict of str to float, optional
        Level in electrons per LR pixel, by band name, from which a pixel saturates. Default
        :data:`euclid_polish.instrument.STAR_SATURATION_WELL_E`.
    rect_min_px, rect_max_px : int, optional
        Smallest and largest side of a rectangle in LR pixels.
    max_rects : int, optional
        Largest number of rectangles at one peak.

    Raises
    ------
    ValueError
        If the sides do not satisfy ``0 < rect_min_px <= rect_max_px``, or ``max_rects`` is below 1.
    """

    def __init__(
        self,
        *,
        well_e: dict[str, float] | None = None,
        rect_min_px: int = 3,
        rect_max_px: int = 6,
        max_rects: int = 3,
    ):
        self._well_e = dict(well_e if well_e is not None
                            else STAR_SATURATION_WELL_E)
        self.rect_min_px = int(rect_min_px)
        self.rect_max_px = int(rect_max_px)
        self.max_rects = int(max_rects)
        if not (0 < self.rect_min_px <= self.rect_max_px):
            raise ValueError("require 0 < rect_min_px ≤ rect_max_px")
        if self.max_rects < 1:
            raise ValueError("max_rects must be ≥ 1")

    # ------------------------------------------------------------------ #
    def well_depth_e(self, band: BandConfig) -> float:
        """Level from which a pixel of ``band`` saturates, in electrons per LR pixel."""
        return self._well_e[band.name]

    def rectangles(self, rng: np.random.Generator
                   ) -> list[tuple[int, int, int, int]]:
        """Draw the rectangles of one blackout.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        list of tuple of int
            One to ``max_rects`` rectangles ``(x0, y0, width, height)`` in pixels relative to the peak. The
            first contains the peak and the others overlap the first.
        """
        lo, hi = self.rect_min_px, self.rect_max_px + 1
        w = int(rng.integers(lo, hi))
        h = int(rng.integers(lo, hi))
        x0 = int(rng.integers(-(w - 1), 1))          # origin ∈ [x0, x0+w-1]
        y0 = int(rng.integers(-(h - 1), 1))
        rects = [(x0, y0, w, h)]
        bx0, by0, bw, bh = rects[0]
        for _ in range(int(rng.integers(1, self.max_rects + 1)) - 1):
            rw = int(rng.integers(lo, hi))
            rh = int(rng.integers(lo, hi))
            # x-range [nx0, nx0+rw-1] must intersect [bx0, bx0+bw-1] → overlap.
            nx0 = int(rng.integers(bx0 - (rw - 1), bx0 + bw))
            ny0 = int(rng.integers(by0 - (rh - 1), by0 + bh))
            rects.append((nx0, ny0, rw, rh))
        return rects


def saturation_mask_probability(
    well_ratio: np.ndarray | float,
    *,
    near_well: float,
    bright: float,
    ratio_start: float,
    ratio_full: float,
) -> np.ndarray:
    """Probability that a source is blacked out, given its brightness.

    The probability is ``near_well`` up to ``ratio_start``. From there it rises linearly in the logarithm of
    the ratio and reaches ``bright`` at ``ratio_full``.

    Parameters
    ----------
    well_ratio : ndarray or float
        Peak of the source over the full well.
    near_well : float
        Probability just above the well.
    bright : float
        Probability of the brightest sources. Below ``near_well`` it counts as ``near_well``, so a brighter
        source is never masked less often than a fainter one.
    ratio_start, ratio_full : float
        Where the rise starts and ends.

    Returns
    -------
    ndarray
        Probabilities in the shape of ``well_ratio``.

    Raises
    ------
    ValueError
        If a probability is outside [0, 1], or not ``0 < ratio_start < ratio_full``.
    """
    for name, value in (("near_well", near_well), ("bright", bright)):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} probability must be in [0, 1]")
    if not 0.0 < float(ratio_start) < float(ratio_full):
        raise ValueError("well ratios must satisfy 0 < ratio_start < ratio_full")
    ratio = np.maximum(np.asarray(well_ratio, dtype=np.float64), float(ratio_start))
    ramp = np.clip(
        np.log10(ratio / float(ratio_start))
        / np.log10(float(ratio_full) / float(ratio_start)),
        0.0,
        1.0,
    )
    low = float(near_well)
    high = max(float(bright), low)
    return low + (high - low) * ramp


@dataclass(frozen=True)
class _Blackout:
    """Checked settings of one call of :func:`apply_saturation_masking`."""

    near_well: float
    bright: float
    ratio_start: float
    ratio_full: float
    extended_well_factor: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.near_well <= 1.0:
            raise ValueError("mask_probability must be in [0, 1]")
        if not 0.0 <= self.bright <= 1.0:
            raise ValueError("bright_mask_probability must be in [0, 1]")
        if not 0.0 < self.ratio_start < self.ratio_full:
            raise ValueError("bright_well_ratios must satisfy 0 < start < full")
        if not self.extended_well_factor >= 1.0:
            raise ValueError("extended_well_factor must be >= 1")


def _light_like(lr_4ch: np.ndarray, light: np.ndarray | None, name: str) -> np.ndarray | None:
    """``light`` as an array, checked to have the shape of the observation."""
    if light is None:
        return None
    light = np.asarray(light)
    if light.shape != lr_4ch.shape:
        raise ValueError(f"{name} shape {light.shape} must match lr_4ch shape {lr_4ch.shape}")
    return light


def _mostly_galaxy(trigger: np.ndarray, star: np.ndarray, wells: np.ndarray,
                   peaks: np.ndarray) -> np.ndarray:
    """Which sources have less than half of their peak from stars, in the band farthest above its well.

    ``peaks`` has the row and column of the peak of each source.
    """
    extended = np.zeros(len(peaks), dtype=bool)
    for i, (y, x) in enumerate(peaks):
        band = int(np.argmax(trigger[y, x] / wells))
        extended[i] = star[y, x, band] < 0.5 * trigger[y, x, band]
    return extended


def _choose_sources(trigger: np.ndarray, star: np.ndarray | None, wells: np.ndarray, saturated: np.ndarray,
                    settings: _Blackout, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw which sources are blacked out: the pixels of the chosen stars and those of the chosen galaxies."""
    nothing = np.zeros_like(saturated)
    if settings.near_well >= 1.0 and star is None:
        return saturated, nothing
    source_labels, n_sources = label(saturated)
    if n_sources == 0:
        return nothing, nothing
    ids = np.arange(1, n_sources + 1)
    # The band of a source that is farthest above its well sets how likely the source is blacked out.
    well_ratio = np.max(trigger / wells.reshape((1, 1, -1)), axis=-1)
    peak_ratio = np.asarray(maximum(well_ratio, labels=source_labels, index=ids), dtype=np.float64)
    extended = np.zeros(n_sources, dtype=bool)
    if star is not None:
        extended = _mostly_galaxy(trigger, star, wells,
                                  np.asarray(maximum_position(well_ratio, labels=source_labels, index=ids)))
        peak_ratio = np.where(extended, peak_ratio / settings.extended_well_factor, peak_ratio)
    chosen = np.ones(n_sources, dtype=bool)
    if settings.near_well < 1.0:
        chosen = rng.random(n_sources) < saturation_mask_probability(
            peak_ratio, near_well=settings.near_well, bright=settings.bright,
            ratio_start=settings.ratio_start, ratio_full=settings.ratio_full)
    return np.isin(source_labels, ids[chosen & ~extended]), np.isin(source_labels, ids[chosen & extended])


def _black_out_stars(channel: np.ndarray, trigger: np.ndarray, saturated: np.ndarray,
                     model: StarSaturationModel, rng: np.random.Generator) -> None:
    """Zero the bounding box of every saturated region of one band, and the rectangles at its peak."""
    height, width = channel.shape
    labelled, _ = label(saturated)
    for region in find_objects(labelled):
        if region is None:
            continue
        rows, columns = region
        light = trigger[rows, columns]
        peak_y, peak_x = np.unravel_index(int(np.argmax(light)), light.shape)
        center_y, center_x = rows.start + int(peak_y), columns.start + int(peak_x)
        channel[rows, columns] = 0.0
        for (x0, y0, w, h) in model.rectangles(rng):
            top, left = center_y + y0, center_x + x0
            channel[max(0, top):max(0, min(height, top + h)), max(0, left):max(0, min(width, left + w))] = 0.0


def apply_saturation_masking(
    lr_4ch: np.ndarray,
    model: StarSaturationModel,
    rng: np.random.Generator,
    *,
    band_names: Sequence[str],
    trigger: np.ndarray | None = None,
    star_trigger: np.ndarray | None = None,
    mask_probability: float = 1.0,
    bright_mask_probability: float | None = None,
    bright_well_ratios: tuple[float, float] = SATURATION_MASK_RAMP_WELL_RATIOS,
    extended_well_factor: float = SATURATION_EXTENDED_WELL_FACTOR,
) -> None:
    """Zero the saturated sources of an observation in place.

    Connected pixels above the well in any band are one source. Whether it is blacked out is drawn once for
    all bands. In each band where it saturates, the bounding box of the saturated pixels goes to 0, and so do
    the rectangles of :meth:`StarSaturationModel.rectangles` at the peak.

    Parameters
    ----------
    lr_4ch : ndarray, shape (H, W, C), electrons per LR pixel
        The observation. It is changed.
    model : StarSaturationModel
        Wells and shapes.
    rng : numpy.random.Generator
        Random source.
    band_names : sequence of str
        Bands of the last axis.
    trigger : ndarray, shape (H, W, C), optional
        The scene before noise and artifacts, which decides what saturates. Without it ``lr_4ch`` decides,
        and cosmic rays and hot pixels can then black out patches as large as a star.
    star_trigger : ndarray, shape (H, W, C), optional
        The part of the trigger that comes from stars. A source with less than half of its peak from stars
        then counts as galaxy light: its well is ``extended_well_factor`` times higher, and it loses only the
        pixels above that level. Without it every source counts as a star.
    mask_probability : float, optional
        Probability of a blackout just above the well. At 0 nothing is blacked out.
    bright_mask_probability : float, optional
        Probability for the brightest sources, see :func:`saturation_mask_probability`. None means the same
        for all.
    bright_well_ratios : tuple of float, optional
        Peak over well where the probability starts to rise, and where it ends.
    extended_well_factor : float, optional
        Well of galaxy light over the well of stars, at least 1.

    Raises
    ------
    ValueError
        If a probability, ratio or factor is out of range, or the arrays differ in shape.
    """
    probability = float(mask_probability)
    settings = _Blackout(
        near_well=probability,
        bright=probability if bright_mask_probability is None else float(bright_mask_probability),
        ratio_start=float(bright_well_ratios[0]), ratio_full=float(bright_well_ratios[1]),
        extended_well_factor=float(extended_well_factor))
    trigger = _light_like(lr_4ch, trigger, "trigger")
    if trigger is None:
        trigger = lr_4ch
    star = _light_like(lr_4ch, star_trigger, "star_trigger")
    if probability <= 0.0:
        return
    wells = np.asarray([model.well_depth_e(EUCLID[name]) for name in band_names], dtype=np.float32)
    saturated = trigger >= wells.reshape((1, 1, -1))
    stars, galaxies = _choose_sources(trigger, star, wells, np.any(saturated, axis=-1), settings, rng)
    for k in range(len(band_names)):
        channel, light = lr_4ch[..., k], trigger[..., k]
        channel[galaxies & (light >= settings.extended_well_factor * wells[k])] = 0.0
        _black_out_stars(channel, light, saturated[..., k] & stars, model, rng)
