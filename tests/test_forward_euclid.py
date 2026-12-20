"""The calibrated Euclid model, its recipes, and the seams of the simulator behind it."""

import logging
from dataclasses import dataclass, fields

import numpy as np
import pytest
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.forward import RECIPES, EuclidForwardModel, artifacts, noise, observation_config
from euclid_polish.image import Image, Role
from euclid_polish.image.wcs import FitsWCS
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, PSFModel
from euclid_polish.psf.model import CallablePSF, ElasticWarp, EnsemblePSF
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.training.forward_onthefly import OnTheFlyForward

NAMES = EUCLID.band_names


def _scene(side=64, level=20.0, **kwargs) -> Image:
    return Image(np.full((side, side, 4), level, np.float32), 0.05, NAMES, is_clean=True, **kwargs)


def _sets(n=3) -> dict[str, PSFSet]:
    return {band.name: PSFSet.from_psfs([PSF.gaussian(band.psf_fwhm_arcsec * (1 + 0.1 * i), 0.05, size=31)
                                         for i in range(n)]) for band in EUCLID.bands}


# -- recipes ---------------------------------------------------------------- #

def test_the_training_recipe_is_what_live_training_uses():
    live = OnTheFlyForward(_sets(), inject_stars=False)
    assert live._sim.config == observation_config("training")


def test_the_legacy_recipe_is_the_class_default():
    assert observation_config("legacy") == ObservationSimulatorConfig()


def test_blank_pixels_off_is_none():
    config = observation_config("training", blank_pixels="off")
    assert config.blank_pixels is None
    assert config == observation_config("training", blank_pixels=None)
    with pytest.raises(ValueError, match="bright_star_trails needs blank_pixels"):
        ObservationSimulatorConfig(blank_pixels="off", bright_star_trails=True)


def test_recipes_name_real_settings():
    names = {field.name for field in fields(ObservationSimulatorConfig)}
    assert all(set(recipe) <= names for recipe in RECIPES.values())


def test_clean_is_psf_and_pixels_only():
    model = EuclidForwardModel(PSFModel.gaussian(), recipe="clean")
    scene = _scene()
    scene.data[32, 32] += 1e8
    one, two = model.observe(scene, rng=1), model.observe(scene, rng=2)
    np.testing.assert_array_equal(one.lr.data, two.lr.data)
    assert one.lr.data.max() > 1e6
    assert one.lr.role is Role.LR and one.truth.role is Role.HR


def test_unknown_names_say_what_exists():
    with pytest.raises(ValueError, match="'training', 'legacy', 'clean'"):
        EuclidForwardModel(PSFModel.gaussian(), recipe="trainig")
    with pytest.raises(TypeError, match="psf_warp_prob"):
        EuclidForwardModel(PSFModel.gaussian(), psf_wrap_prob=0.1)


def test_config_and_repr():
    model = EuclidForwardModel(PSFModel.gaussian(), blank_pixels="q1")
    assert model.config.blank_pixels == "q1"
    assert model.config.psf_warp_prob == 0.0                      # the Gaussian model brings no warp
    assert repr(model) == (
        "EuclidForwardModel(recipe='training', psf=EnsemblePSF(VIS: 1, Y_E: 1, J_E: 1, H_E: 1, "
        "unrotated_prob=1, warp=None), blank_pixels='q1')")
    assert "warp=ElasticWarp(prob=1.0" in repr(EuclidForwardModel(_sets()))


def test_missing_psf_files_are_an_error_with_a_way_out(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "EUCLID_PSF_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"PSFModel\.gaussian") as error:
        EuclidForwardModel()
    assert str(tmp_path) in str(error.value)


def test_a_psf_model_brings_its_own_warp():
    with pytest.raises(ValueError, match="psf_warp_prob"):
        EuclidForwardModel(PSFModel.gaussian(), psf_warp_prob=0.5)


def test_same_pixels_as_the_simulator():
    model = EuclidForwardModel(_sets(), recipe="training")
    simulator = ObservationSimulator(psf_sets_by_band=_sets(), config=observation_config("training"))
    expected, _ = simulator.process(_scene(), np.random.default_rng(5))
    np.testing.assert_array_equal(model.observe(_scene(), rng=5).lr.data, expected.data)


class _NominalScale(PSFModel):
    """Gaussians on a grid twice as fine as the one of the simulator."""

    instrument = EUCLID

    def sample(self, rng):
        return None

    def kernel(self, band, sample):
        return PSF.gaussian(EUCLID[band].psf_fwhm_arcsec, 0.025)


def test_kernels_of_a_psf_model_are_put_on_the_grid():
    scene = _scene(level=0.0)
    scene.data[31, 31] = 1e5
    psfs = {name: _NominalScale().kernel(name, None) for name in NAMES}
    np.testing.assert_array_equal(
        EuclidForwardModel(_NominalScale(), recipe="clean").observe(scene, rng=1).lr.data,
        EuclidForwardModel(psfs, recipe="clean", psf_unrotated_prob=1.0).observe(scene, rng=1).lr.data)


# -- simulator: where the PSF comes from ------------------------------------ #

def test_a_psf_model_gives_the_same_pixels_as_its_sets():
    config = ObservationSimulatorConfig(psf_warp_prob=0.7)
    warp = ElasticWarp(0.7, config.psf_warp_alpha_max, config.psf_warp_sigma)
    by_model = ObservationSimulator(psf=EnsemblePSF(
        _sets(), warp=warp, unrotated_prob=config.psf_unrotated_prob))
    by_sets = ObservationSimulator(psf_sets_by_band=_sets(), config=config)
    assert by_model.config == config
    for seed in range(3):
        one, two = (s.process(_scene(), np.random.default_rng(seed))[0].data for s in (by_model, by_sets))
        np.testing.assert_array_equal(one, two)


def test_a_psf_dict_follows_the_settings():
    config = ObservationSimulatorConfig(psf_warp_prob=0.7)
    one, two = (ObservationSimulator(config=config, **{key: _sets()}) for key in ("psf", "psf_sets_by_band"))
    np.testing.assert_array_equal(one.process(_scene(), np.random.default_rng(1))[0].data,
                                  two.process(_scene(), np.random.default_rng(1))[0].data)


def test_a_missing_band_is_an_error_unless_asked_for(caplog):
    sets = _sets()
    del sets["J_E"]
    with pytest.raises(ValueError, match="no PSF for J_E"):
        ObservationSimulator(psf_sets_by_band=sets)
    with caplog.at_level(logging.WARNING):
        ObservationSimulator(psf_sets_by_band=sets, gaussian_fallback=True)
    assert "J_E" in caplog.text


def test_an_unknown_band_is_an_error_even_with_the_fallback():
    with pytest.raises(ValueError, match="Y_band"):
        ObservationSimulator(psfs_by_band={"Y_band": PSF.gaussian(0.3, 0.05)}, gaussian_fallback=True)


def test_one_source_of_the_psf():
    with pytest.raises(ValueError, match="once"):
        ObservationSimulator(psf=_sets(), psf_sets_by_band=_sets())


def test_stages_that_need_measured_kernels_say_so():
    moving = CallablePSF(lambda rng: {band.name: PSF.gaussian(band.psf_fwhm_arcsec, 0.05)
                                       for band in EUCLID.bands})
    ObservationSimulator(psf=moving).process(_scene(), np.random.default_rng(1))
    with pytest.raises(ValueError, match="EnsemblePSF"):
        ObservationSimulator(psf=moving, config=ObservationSimulatorConfig(nisp_psf_taper=True))
    with pytest.raises(ValueError, match="randomize_psf"):
        ObservationSimulator(psf=moving, config=ObservationSimulatorConfig(randomize_psf=False))


@pytest.mark.parametrize("scale", [0.03, 0.07])
def test_a_rebin_that_is_not_whole_is_an_error(scale):
    with pytest.raises(ValueError, match=f"{scale}"):
        ObservationSimulator(config=ObservationSimulatorConfig(hr_pixel_scale=scale), gaussian_fallback=True)


# -- simulator: extra parts -------------------------------------------------- #

def test_an_extra_artifact_changes_no_other_draw():
    plain = ObservationSimulator(psf_sets_by_band=_sets())
    extra = ObservationSimulator(psf_sets_by_band=_sets(), extra_artifacts=[artifacts.HotPixels(0.02)])
    rng_plain, rng_extra = np.random.default_rng(4), np.random.default_rng(4)
    one, two = plain.process(_scene(), rng_plain)[0].data, extra.process(_scene(), rng_extra)[0].data
    assert rng_plain.bit_generator.state == rng_extra.bit_generator.state
    changed = one != two
    assert 0.0 < changed.mean() < 0.05
    assert np.all(two[changed] > one[changed])


@dataclass(frozen=True)
class _Offset(noise.NoiseModel):
    """A constant, to see where the noise goes."""

    value: float

    def apply(self, signal_e, band, state, rng):
        return signal_e + self.value


@pytest.mark.parametrize("add_noise", [True, False])
def test_a_noise_model_replaces_the_mosaic_noise(add_noise):
    config = ObservationSimulatorConfig(add_noise=add_noise, add_artifacts=False, add_saturation=False)
    simulator = ObservationSimulator(psf_sets_by_band=_sets(), config=config, noise_model=_Offset(3.0))
    clean = ObservationSimulator(psf_sets_by_band=_sets(), config=ObservationSimulatorConfig(
        add_noise=False, add_artifacts=False, add_saturation=False))
    # Without mosaic noise the PSF is the first draw of both.
    np.testing.assert_allclose(
        simulator.process(_scene(), np.random.default_rng(1))[0].data,
        clean.process(_scene(), np.random.default_rng(1))[0].data + 3.0, rtol=1e-6)


def test_a_noise_model_keeps_artifacts_and_blanks():
    model = EuclidForwardModel(_sets(), noise=noise.GaussianNoise(30.0))
    stars = np.zeros((256, 256, 4), np.float32)
    stars[100, 100] = 1e8
    lr = model.observe(_scene(256, level=0.0), stars=stars, rng=3).lr.data
    assert not lr[49:52, 49:52].any()
    assert 25.0 < np.median(np.abs(lr)) * 1.4826 < 35.0


def test_the_observation_keeps_the_sky_position():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix = [10.0, -5.0], [32.5, 32.5]
    wcs.wcs.cdelt = [-0.05 / 3600, 0.05 / 3600]
    result = EuclidForwardModel(_sets()).observe(_scene(fits_wcs=FitsWCS.from_wcs(wcs)), rng=1)
    here = result.truth.fits_wcs.to_wcs().pixel_to_world(10.5, 10.5)
    assert here.separation(result.lr.fits_wcs.to_wcs().pixel_to_world(5, 5)).arcsec < 1e-3


# -- live training ------------------------------------------------------------ #

def _field(side=80) -> np.ndarray:
    return np.full((side, side, 4), 20.0, np.float32)


def _live(*args, **kwargs) -> OnTheFlyForward:
    return OnTheFlyForward(*args, seed=3, crops_per_field=2, hr_crop_size=32, inject_stars=False, **kwargs)


@pytest.mark.parametrize("wrap", [False, True])
def test_live_training_takes_a_simulator(wrap):
    simulator = EuclidForwardModel(_sets()) if wrap else ObservationSimulator(
        psf_sets_by_band=_sets(), config=observation_config("training"))
    injected, own = _live(simulator=simulator), _live(_sets())
    assert injected.blank_pixels == own.blank_pixels == Config.TRAIN_BLANK_PIXELS
    for one, two in zip(injected.crops(_field()), own.crops(_field()), strict=True):
        np.testing.assert_array_equal(one, two)


def test_settings_that_a_simulator_would_ignore_are_refused():
    simulator = EuclidForwardModel(_sets())
    with pytest.raises(ValueError, match="psf_warp_prob"):
        _live(simulator=simulator, psf_warp_prob=0.123)
    with pytest.raises(ValueError, match="psf_sets"):
        _live(_sets(), simulator=simulator)
    with pytest.raises(ValueError, match="psf_sets"):
        _live()
    with pytest.raises(TypeError, match="str"):
        _live(simulator="training")


def test_a_scale_that_the_grids_do_not_have_is_an_error():
    with pytest.raises(ValueError, match=r"scale must be 2, got 4.*0\.05 arcsec"):
        _live(_sets(), scale=4)


def test_the_live_scene_has_the_pixel_scale_of_the_simulator():
    fine = {band.name: PSFSet.from_psfs([PSF.gaussian(band.psf_fwhm_arcsec, 0.025, size=31)])
            for band in EUCLID.bands}
    live = _live(fine, pixel_scale_arcsec=0.025, scale=4)
    assert live._sim.instrument.rebin == 4
    lr, hr = live.crops(_field())
    assert lr.shape == (2, 8, 8, 4) and hr.shape == (2, 32, 32, 4)
