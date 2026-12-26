"""Stars between the pixel centers: input and target at the exact position, and the default unchanged."""

from __future__ import annotations

import math

import numpy as np
import pytest

import euclid_polish as ep
from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.photometry import ab_mag_to_electrons
from euclid_polish.sky.generation.scene_stars import _deposit_star, inject_random_stars, subpixel_weights
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior
from euclid_polish.sky.observation.observation_config import EXACT, NEAREST_PIXEL
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.target_blur import blur_target_array
from tests.golden.make_forward_golden import psf_sets, star_prior

SIDE = 64
SIGMA = 0.066 / 0.05 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
MAGNITUDES = {"VIS": 18.0, "Y_E": 17.8, "J_E": 17.6, "H_E": 17.5}


def _plane(x: float, y: float, positions: str) -> np.ndarray:
    canvas = np.zeros((SIDE, SIDE, 4), np.float32)
    _deposit_star(canvas, x, y, MAGNITUDES["VIS"], band_magnitudes=MAGNITUDES, positions=positions)
    return canvas


def _gaussian(x: float, y: float) -> np.ndarray:
    rows, columns = np.mgrid[:SIDE, :SIDE]
    values = np.exp(-0.5 * ((rows - y) ** 2 + (columns - x) ** 2) / SIGMA**2)
    return values / values.sum()


def _center(image: np.ndarray) -> tuple[float, float]:
    rows, columns = np.indices(image.shape)
    return float((columns * image).sum() / image.sum()), float((rows * image).sum() / image.sum())


@pytest.mark.parametrize(("x", "y"), [(31.5, 32.0), (30.27, 33.41), (32.0, 32.0), (32.49, 31.51)])
def test_the_target_of_an_exact_star_is_the_gaussian_at_its_position(x, y):
    plane = _plane(x, y, EXACT)
    flux = ab_mag_to_electrons(MAGNITUDES["VIS"], Config.get_band("VIS"))
    assert plane[..., 0].sum() == pytest.approx(flux, rel=1e-5)
    true = _gaussian(x, y)
    target = blur_target_array(plane, pixel_scale_arcsec=0.05)[..., 0] / flux
    assert np.abs(target - true).max() < 1e-3 * true.max()


def test_a_star_on_the_nearest_pixel_misses_its_position():
    x, y = 31.6, 32.4
    true = _gaussian(x, y)
    flux = ab_mag_to_electrons(MAGNITUDES["VIS"], Config.get_band("VIS"))
    target = blur_target_array(_plane(x, y, NEAREST_PIXEL), pixel_scale_arcsec=0.05)[..., 0] / flux
    assert np.abs(target - true).max() > 0.4 * true.max()


def test_the_observation_moves_the_star_to_the_same_position():
    def observed(x: float, positions: str) -> np.ndarray:
        config = ObservationSimulatorConfig(
            add_noise=False, add_artifacts=False, add_saturation=False, randomize_psf=False,
            add_distant_star_wings=False, blank_pixels=None, star_positions=positions)
        simulator = ObservationSimulator(psf_sets_by_band=psf_sets(), config=config)
        empty = Image(data=np.zeros((SIDE, SIDE, 4), np.float32), pixel_scale_arcsec=0.05,
                      band_names=Config.LR_INPUT_BAND_NAMES, is_clean=True)
        lr, _ = simulator.process(empty, rng=np.random.default_rng(1), star_hr_4ch=_plane(x, 32.0, positions),
                                  star_positions=positions)
        return np.asarray(lr.data)[..., 0]

    middle, exact = observed(32.0, NEAREST_PIXEL), observed(31.6, EXACT)
    # In LR pixels, which are twice as wide.
    assert _center(exact)[0] - _center(middle)[0] == pytest.approx(-0.2, abs=0.01)
    np.testing.assert_array_equal(observed(31.6, NEAREST_PIXEL), middle)
    assert exact.sum() == pytest.approx(middle.sum(), rel=1e-3)


def test_the_weights_neither_lose_light_nor_widen_the_star():
    for offset in (-0.5, -0.2, 0.0, 0.31, 0.5):
        weights = subpixel_weights(offset)
        pixels = np.arange(weights.size) - weights.size // 2
        assert weights.sum() == pytest.approx(1.0)
        assert (weights * pixels).sum() == pytest.approx(offset, abs=0.01)
        # A point has no width. Split between two pixels it would have 0.25 square pixels at an offset of 0.5.
        assert abs((weights * (pixels - offset) ** 2).sum()) < 0.04
    np.testing.assert_allclose(subpixel_weights(0.0), np.eye(17)[8], atol=1e-12)


@pytest.mark.parametrize(("x", "y"), [(0.3, 0.4), (62.6, 63.3), (-0.4, 5.2)])
def test_a_star_at_the_edge_keeps_what_falls_inside(x, y):
    shifted = np.zeros((SIDE + 40, SIDE + 40, 4), np.float32)
    _deposit_star(shifted, x + 20, y + 20, 18.0, band_magnitudes=MAGNITUDES, positions=EXACT)
    np.testing.assert_allclose(_plane(x, y, EXACT), shifted[20:-20, 20:-20], rtol=2e-3, atol=1e-2)


def test_the_choice_draws_nothing_and_the_default_is_the_nearest_pixel():
    prior = EmpiricalStellarPrior.from_payload(star_prior())
    canvases, states, records = [], [], []
    for keywords in ({}, {"positions": NEAREST_PIXEL}, {"positions": EXACT}):
        canvas, rng = np.zeros((SIDE, SIDE, 4), np.float32), np.random.default_rng(3)
        records.append(inject_random_stars(canvas, rng, n_stars=5, stellar_prior=prior, **keywords))
        canvases.append(canvas)
        states.append(rng.bit_generator.state)
    assert states[0] == states[1] == states[2] and records[0] == records[1] == records[2]
    np.testing.assert_array_equal(canvases[0], canvases[1])
    assert np.count_nonzero(canvases[0][..., 0]) == 5 < np.count_nonzero(canvases[2][..., 0])


def test_live_training_moves_input_and_target_together():
    def crops(positions: str):
        live = OnTheFlyForward(psf_sets(), seed=4, crops_per_field=1, hr_crop_size=SIDE, inject_stars=True,
                               star_prior_payload=star_prior(), star_positions=positions, blank_pixels=None,
                               add_noise=False, add_artifacts=False, star_density_arcmin2=2000.0)
        return live.crops(np.zeros((SIDE, SIDE, 4), np.float32))

    (near_lr, near_hr), (exact_lr, exact_hr) = crops(NEAREST_PIXEL), crops(EXACT)
    assert not np.array_equal(near_lr, exact_lr) and not np.array_equal(near_hr, exact_hr)
    assert np.sum(exact_hr) == pytest.approx(np.sum(near_hr), rel=0.05)


def test_combinations_that_do_not_work_are_refused():
    with pytest.raises(ValueError, match="star_positions must be one of"):
        ObservationSimulatorConfig(star_positions="v2")
    with pytest.raises(ValueError, match="needs target_fwhm_arcsec=0.066"):
        OnTheFlyForward(psf_sets(), star_positions=EXACT, target_fwhm_arcsec=0.1)


# -- the public forward model and scenes -- #

def test_the_public_forward_model_refuses_halos_of_exact_stars_at_once():
    # `observe` has no place for the list of the stars that the halos need.
    for effect in ({"bright_star_far_field": True}, {"bright_star_trails": True, "blank_pixels": "dr1"}):
        with pytest.raises(ValueError, match="EuclidForwardModel cannot draw the far field or the trails"):
            ep.EuclidForwardModel(ep.PSFModel.gaussian(), star_positions=EXACT, **effect)

def _clean_model(positions: str) -> ep.EuclidForwardModel:
    return ep.EuclidForwardModel(ep.PSFModel.gaussian(), recipe="clean", star_positions=positions)


def test_scenes_and_forward_model_keep_the_position_of_a_star():
    scene, stars = ep.SersicScenes(size=128, n_galaxies=0, n_stars=1, star_positions=EXACT).draw_with_stars(rng=3)
    [star] = scene.metadata["stars"]
    assert star["x_pix"] % 1 and star["y_pix"] % 1
    truth = _clean_model(EXACT).observe(scene, stars=stars, rng=1).truth.data
    target = blur_target_array(np.asarray(truth), pixel_scale_arcsec=0.05)[..., 0]
    assert _center(target) == pytest.approx((star["x_pix"], star["y_pix"]), abs=0.01)
    np.testing.assert_allclose(ep.SersicScenes(
        size=128, n_galaxies=0, n_stars=1, star_positions=EXACT).draw(rng=3).data, stars)


@pytest.mark.parametrize(("scenes", "model"), [(NEAREST_PIXEL, EXACT), (EXACT, NEAREST_PIXEL)])
def test_a_star_plane_made_with_other_positions_is_refused(scenes, model):
    scene, stars = ep.SersicScenes(size=128, n_stars=3, star_positions=scenes).draw_with_stars(rng=3)
    with pytest.raises(ValueError, match=f"star_positions='{model}'.*'{scenes}'"):
        _clean_model(model).observe(scene, stars=stars, rng=1)
    _clean_model(scenes).observe(scene, stars=stars, rng=1)
    _clean_model(model).observe(scene, rng=1)


def test_scenes_with_stars_on_pixels_are_unchanged():
    scene, stars = ep.SersicScenes(size=128, n_stars=3).draw_with_stars(rng=3)
    assert "star_positions" not in scene.metadata
    assert np.count_nonzero(stars[..., 0]) == 3 and stars.min() == 0.0
    with pytest.raises(ValueError, match="star_positions"):
        ep.SersicScenes(star_positions="middle")
