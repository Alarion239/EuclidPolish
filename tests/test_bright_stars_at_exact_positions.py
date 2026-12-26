"""The far field and the trails of bright stars that lie between the pixel centers."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.forward.record_sets.starfull import observe_with_stars
from euclid_polish.image import Image
from euclid_polish.photometry import MAGNITUDE_COLUMNS, ab_mag_to_electrons
from euclid_polish.sky.generation.scene_stars import deposit_point, deposit_star_record, star_points
from euclid_polish.sky.observation.observation_config import EXACT, NEAREST_PIXEL
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.sky.observation.star_points import StarPoints
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.settings import ObservationSettings
from euclid_polish.training.target_blur import blur_target_array
from tests.golden.make_forward_golden import star_prior
from tests.test_bright_stars import _sets

SIDE = 600
EFFECTS = {"bright_star_far_field": True, "nisp_psf_taper": True, "off_field_stars": False}


@pytest.fixture(scope="module")
def sets():
    return _sets()


def _star(x: float, y: float, mag: float) -> dict:
    return {"type": "star", "x_pix": x, "y_pix": y, **dict.fromkeys(MAGNITUDE_COLUMNS.values(), mag)}


def _empty() -> Image:
    return Image(data=np.zeros((SIDE, SIDE, 4), np.float32), pixel_scale_arcsec=0.05,
                 band_names=Config.LR_INPUT_BAND_NAMES, is_clean=True)


def _observed(sets, stars: list[dict], positions: str, *, seed: int = 1, **changes) -> np.ndarray:
    config = ObservationSimulatorConfig(add_noise=False, add_artifacts=False, add_saturation=False,
                                        randomize_psf=False, star_positions=positions, **{**EFFECTS, **changes})
    simulator = ObservationSimulator(psf_sets_by_band=sets, config=config)
    lr, _ = observe_with_stars(simulator, _empty(), stars, np.random.default_rng(seed))
    return np.asarray(lr.data)


@pytest.mark.parametrize("effects", [{}, {"bright_star_trails": True, "blank_pixels": "dr1"},
                                     {"off_field_stars": True}])
def test_on_a_pixel_center_both_positions_give_the_same_observation(sets, effects):
    stars = [_star(300.0, 280.0, 11.0), _star(90.0, 410.0, 13.5)]
    np.testing.assert_allclose(_observed(sets, stars, EXACT, **effects),
                               _observed(sets, stars, NEAREST_PIXEL, **effects), rtol=1e-4, atol=1e-2)


def test_one_star_between_the_pixels_has_one_halo_of_the_right_brightness(sets):
    middle = _observed(sets, [_star(300.0, 300.0, 11.0)], EXACT)
    between = _observed(sets, [_star(300.5, 299.6, 11.0)], EXACT)
    # Beyond the join of kernel and far field, at 6.5 arcsec, all light is that of the far field.
    rows, columns = np.indices(middle.shape[:2]) * 0.1
    far = np.hypot(rows - 14.95, columns - 14.95) > 7.0
    for k in range(4):
        assert between[..., k][far].sum() == pytest.approx(middle[..., k][far].sum(), rel=0.01)
        assert between[..., k].sum() == pytest.approx(middle[..., k].sum(), rel=0.01)


def test_the_halo_is_centered_on_the_exact_position(sets):
    # Two HR pixels are one LR pixel, so a star one LR pixel on gives the same picture one pixel on.
    first = _observed(sets, [_star(300.4, 300.3, 11.0)], EXACT)
    second = _observed(sets, [_star(302.4, 300.3, 11.0)], EXACT)
    np.testing.assert_allclose(second[:, 1:], first[:, :-1], rtol=2e-3, atol=0.05)


def test_exact_stars_with_a_far_field_need_the_list_of_the_stars(sets):
    star, plane = _star(300.4, 300.3, 11.0), np.zeros((SIDE, SIDE, 4), np.float32)
    deposit_star_record(plane, star, positions=EXACT)
    simulator = ObservationSimulator(psf_sets_by_band=sets, config=ObservationSimulatorConfig(
        star_positions=EXACT, bright_star_far_field=True))
    with pytest.raises(ValueError, match="need star_points"):
        simulator.process(_empty(), np.random.default_rng(1), star_hr_4ch=plane, star_positions=EXACT)
    # Without stars there is nothing to list.
    simulator.process(_empty(), np.random.default_rng(1))


def test_star_points_hold_what_the_plane_holds():
    stars = [_star(300.0, 280.0, 11.0), _star(90.0, 410.0, 13.5)]
    plane = np.zeros((SIDE, SIDE, 4), np.float32)
    for star in stars:
        deposit_star_record(plane, star)
    listed, found = star_points(stars), StarPoints.of_plane(plane)
    np.testing.assert_array_equal(listed.row, found.row)
    np.testing.assert_array_equal(listed.column, found.column)
    np.testing.assert_allclose(listed.flux_e, found.flux_e, rtol=1e-6)
    assert star_points([]).flux_e.shape == (0, 4)
    with pytest.raises(ValueError, match="star points need"):
        StarPoints(np.zeros(2), np.zeros(3), np.zeros((2, 4)))


def test_live_training_takes_bright_stars_at_exact_positions(sets):
    settings = ObservationSettings(forward_onthefly=True, bright_stars="on", star_positions=EXACT,
                                   blank_pixels="dr1")
    assert settings.star_positions == EXACT
    live = OnTheFlyForward(sets, seed=4, crops_per_field=1, hr_crop_size=256, inject_stars=True,
                           star_prior_payload=star_prior(), star_density_arcmin2=100.0, star_positions=EXACT,
                           bright_star_far_field=True, nisp_psf_taper=True, off_field_stars=True,
                           bright_star_trails=True, blank_pixels="dr1", infield_bright_stars=True)
    lr, hr = live.crops(np.zeros((SIDE, SIDE, 4), np.float32))
    assert np.isfinite(lr).all() and np.isfinite(hr).all() and hr.max() > 0


def _false_light(flux: float, *, precise: bool) -> float:
    """Largest error, in electrons per pixel, of the target 3 to 14 pixels from an exact star."""
    plane = np.zeros((81, 81, 4), np.float32)
    deposit_point(plane, 40.31, 39.62, [flux] * 4, positions=EXACT, precise=precise)
    target = blur_target_array(plane, pixel_scale_arcsec=0.05)[..., 0]
    rows, columns = np.indices(target.shape)
    distance = np.hypot(rows - 39.62, columns - 40.31)
    true = np.exp(-0.5 * (distance / (0.066 / 0.05 / 2.35482)) ** 2)
    return float(np.abs(target - flux * true / true.sum())[(distance > 4) & (distance < 16)].max())


def test_the_target_of_a_very_bright_star_has_no_false_light_around_it(sets):
    flux = float(ab_mag_to_electrons(12.0, Config.get_band("VIS")))
    assert _false_light(flux, precise=False) > 500 and _false_light(flux, precise=True) < 2
    precise = {name: ObservationSimulatorConfig(star_positions=positions, **more).precise_stars
               for name, positions, more in (("plain", EXACT, {}), ("far", EXACT, EFFECTS), ("pixel", NEAREST_PIXEL, EFFECTS))}
    # Exact positions alone keep the patch that networks were trained with.
    assert precise == {"plain": False, "far": True, "pixel": False}
