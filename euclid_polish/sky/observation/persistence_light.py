"""What the persistence light of single exposures adds to a median-combined mosaic."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit

from euclid_polish.sky.observation.detector_grid import DETECTOR_FACTOR
from euclid_polish.sky.observation.noise import _median_stack_scale, _resampled_exposures


@njit(nogil=True, cache=True)
def _median_shift(noise, light, valid, gain, scale, out):  # pragma: no cover - numba
    """How far light moves the median of the valid exposures, for every pixel that has light.

    This is the median of ``noise + gain * light`` minus the median of ``noise``, times ``scale`` at the
    number of valid exposures. Other pixels of ``out`` stay as they are.
    """
    n_exp = noise.shape[0]
    with_light = np.empty(n_exp)
    without = np.empty(n_exp)
    for y in range(noise.shape[1]):
        for x in range(noise.shape[2]):
            n = 0
            lit = False
            for k in range(n_exp):
                if valid[k, y, x]:
                    with_light[n] = noise[k, y, x] + gain * light[k, y, x]
                    without[n] = noise[k, y, x]
                    if light[k, y, x] != 0.0:
                        lit = True
                    n += 1
            if not lit:
                continue
            for i in range(1, n):          # insertion sort, in place
                a, b = with_light[i], without[i]
                j = i - 1
                while j >= 0 and with_light[j] > a:
                    with_light[j + 1] = with_light[j]
                    j -= 1
                with_light[j + 1] = a
                j = i - 1
                while j >= 0 and without[j] > b:
                    without[j + 1] = without[j]
                    j -= 1
                without[j + 1] = b
            lo, hi = (n - 1) // 2, n // 2
            out[y, x] = (0.5 * (with_light[lo] + with_light[hi])
                         - 0.5 * (without[lo] + without[hi])) * scale[n]


@lru_cache(maxsize=1)
def _exposure_pixel_std() -> float:
    """Single-pixel scatter of the unit detector noise of one exposure on the mosaic grid.

    Persistence light is drawn in this unit.
    """
    layers = _resampled_exposures((384, 384), DETECTOR_FACTOR, 16, np.random.default_rng(20261203))
    return float(layers.std())


def _median_combined_light(light: np.ndarray, valid: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """What the light of single exposures adds to the median stack.

    ``light`` has shape ``(N, H, W)``, in units of the pixel noise of one exposure. The result is in units of
    the noise level of the stack (its MER RMS map). It is the median of the exposure ``noise`` plus the light,
    minus the median of the noise alone, scaled like
    :func:`~euclid_polish.sky.observation.noise.dithered_unit_noise`. With one or two exposures the median is
    the mean and this is exact. With more it depends on the drawn noise and has the right spread.
    """
    n = light.shape[0]
    scale = np.zeros(n + 1)
    for count in range(1, n + 1):
        scale[count] = np.sqrt(count) / (DETECTOR_FACTOR * _median_stack_scale(DETECTOR_FACTOR, count))
    out = np.zeros(light.shape[1:], np.float32)
    _median_shift(noise, light, valid, _exposure_pixel_std(), scale, out)
    return out
