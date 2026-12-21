"""The PSF core and the noise of block means with which the model battery observes an image."""
from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.sky.observation.noise import pixel_scatter_factor
from euclid_polish_lab.eval.battery.reobservation import block_noise_factors, core_kernel


def test_block_noise_starts_at_the_pixel_scatter_and_falls_with_the_block():
    for name in ("VIS", "H_E"):
        band = Config.get_band(name)
        factors = block_noise_factors(band, (1, 2, 4, 8))
        assert factors[0] == pytest.approx(pixel_scatter_factor(band), rel=0.05)
        assert list(factors) == sorted(factors, reverse=True)


def test_the_core_kernel_is_a_centred_unit_sum_cutout():
    y, x = np.mgrid[:31, :31] - 15
    big = np.exp(-(x ** 2 + y ** 2) / (2.0 * 3.0 ** 2))
    big /= big.sum()
    core = core_kernel(big, 9)
    assert core.shape == (9, 9) and core.sum() == pytest.approx(1.0)
    assert np.unravel_index(core.argmax(), core.shape) == (4, 4)
    with pytest.raises(ValueError, match="odd"):
        core_kernel(big, 8)
    with pytest.raises(ValueError, match="smaller"):
        core_kernel(big, 41)
