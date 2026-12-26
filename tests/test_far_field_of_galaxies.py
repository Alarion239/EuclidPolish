"""The light of galaxies beyond the kernel stamp, when the far field of bright stars is on."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.sky.observation.bright_star_light import KernelSpikes
from euclid_polish.sky.observation.far_field import load_far_field_params, render_far_field
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from tests.test_bright_stars import _sets

SIDE = 1200                         # 60 arcsec
FAR = {"bright_star_far_field": True, "nisp_psf_taper": True}


@pytest.fixture(scope="module")
def sets():
    return _sets()


def _observed(sets, galaxies: np.ndarray, **settings) -> np.ndarray:
    """The LR image of a scene of galaxies alone, without noise."""
    config = ObservationSimulatorConfig(add_noise=False, add_artifacts=False, add_saturation=False,
                                        randomize_psf=False, **{**FAR, **settings})
    scene = Image(data=np.repeat(galaxies[..., None], 4, axis=-1).astype(np.float32), pixel_scale_arcsec=0.05,
                  band_names=Config.LR_INPUT_BAND_NAMES, is_clean=True)
    lr, _ = ObservationSimulator(psf_sets_by_band=sets, config=config).process(scene, np.random.default_rng(0))
    return np.asarray(lr.data, np.float64)


def _wide_galaxy(sigma_arcsec: float) -> np.ndarray:
    rows, columns = (np.indices((SIDE, SIDE)) - (SIDE - 1) / 2.0) * 0.05
    return 1e3 * np.exp(-0.5 * (rows ** 2 + columns ** 2) / sigma_arcsec ** 2)


def test_a_wide_galaxy_keeps_its_brightness(sets):
    galaxy = _wide_galaxy(8.0)
    observed = _observed(sets, galaxy)
    true = galaxy.reshape(SIDE // 2, 2, SIDE // 2, 2).sum(axis=(1, 3))
    for k, band in enumerate(Config.LR_INPUT_BAND_NAMES):
        # The far field holds 1.7 to 3.7% of the light; less than 1% leaves the field of 60 arcsec.
        assert 0.99 < observed[..., k].sum() / true.sum() < 1.0 + 1e-4, band


def test_light_that_fills_the_field_keeps_its_brightness(sets):
    observed = _observed(sets, np.full((510, 510), 5.0))
    middle = observed[100:-100, 100:-100]
    np.testing.assert_allclose(middle, 20.0, rtol=5e-3)


def test_a_point_like_galaxy_has_the_far_field_of_the_law(sets):
    galaxy, flux = np.zeros((SIDE, SIDE)), 1e9
    galaxy[600:602, 500:502] = flux / 4         # the four HR pixels of one LR pixel
    observed = _observed(sets, galaxy)
    params, rows, columns = load_far_field_params(), *np.indices((600, 600)) * 0.1
    distance = np.hypot(rows - 30.0, columns - 25.0)
    for k, band in enumerate(Config.LR_INPUT_BAND_NAMES):
        tapered = sets[band].radially_tapered(4.5, 6.5).mean()
        angles, heights = KernelSpikes(params.n_spikes).of(band, tapered, None)
        law = render_far_field((600, 600), np.array([300.0]), np.array([250.0]), np.array([flux]),
                               params.bands[band], params, pixel_scale_arcsec=0.1, angles=angles, rel=heights,
                               r_in=4.5, r_out=6.5)
        beyond = distance > 8.0                 # the kernel ends at 6.5 arcsec
        assert observed[..., k][beyond].sum() == pytest.approx(law[beyond].sum(), rel=0.01), band
        np.testing.assert_allclose(observed[..., k][beyond], law[beyond], rtol=0.01, atol=1e-8 * flux)


def test_galaxies_without_the_far_field_are_unchanged(sets):
    galaxy = _wide_galaxy(3.0)
    plain = _observed(sets, galaxy, bright_star_far_field=False, nisp_psf_taper=False)
    assert plain[..., 0].sum() == pytest.approx(galaxy.sum(), rel=1e-3)
