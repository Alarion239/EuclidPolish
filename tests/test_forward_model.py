"""The forward model built from parts: instruments, noise, artifacts and random streams."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS

from euclid_polish.forward import ForwardModel, Observation, ObservationModel, artifacts, noise
from euclid_polish.image import Image, Role
from euclid_polish.image.wcs import FitsWCS
from euclid_polish.instrument import EUCLID, Band, Instrument
from euclid_polish.psf import PSF, PSFModel

CAMERA = Instrument(
    name="Toy", lr_scale_arcsec=0.3, hr_scale_arcsec=0.1,
    bands=(Band.simple("r", 0.3, psf_fwhm_arcsec=0.5, zeropoint_ab=28.0, exposure_time_s=100.0,
                       sky_mag_ab_arcsec2=23.75, read_noise_e=3.0, n_exposures=4),))
NAMES = EUCLID.band_names


def _scene(side=96, instrument=CAMERA, level=0.0, **kwargs) -> Image:
    pixels = np.full((side, side, len(instrument.bands)), level, np.float32)
    return Image(pixels, instrument.hr_scale_arcsec, instrument.band_names, is_clean=True, **kwargs)


def _model(noise_model=None, parts=(), instrument=CAMERA) -> ForwardModel:
    psfs = {band.name: PSF.gaussian(band.psf_fwhm_arcsec, instrument.hr_scale_arcsec)
            for band in instrument.bands}
    return ForwardModel(psfs, noise_model, parts, instrument)


def test_one_band_and_a_rebin_of_three():
    scene = _scene(100)
    scene.data[49, 49] = 9000.0
    model = _model()
    result = model.observe(scene, rng=1)
    assert isinstance(model, ObservationModel) and isinstance(result, Observation)
    assert result.lr.data.shape == (33, 33, 1) and result.truth.data.shape == (99, 99, 1)
    assert result.lr.pixel_scale_arcsec == 0.3 and result.truth.pixel_scale_arcsec == 0.1
    assert result.lr.role is Role.LR and result.truth.role is Role.HR
    assert result.lr.data.sum() == pytest.approx(9000.0, rel=1e-3)
    assert np.unravel_index(result.lr.data[..., 0].argmax(), (33, 33)) == (16, 16)


def test_stars_pass_the_same_psf_and_join_the_truth():
    scene = _scene()
    stars = np.zeros(scene.data.shape, np.float32)
    stars[40, 50] = 5000.0
    with_light = _scene()
    with_light.data[:] = stars
    result = _model().observe(scene, stars=stars, rng=1)
    np.testing.assert_allclose(result.lr.data, _model().observe(with_light, rng=1).lr.data, atol=0.01)
    np.testing.assert_array_equal(result.truth.data, stars)
    assert not scene.data.any()


def test_the_observation_keeps_the_sky_position():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix = [10.0, -5.0], [48.5, 48.5]
    wcs.wcs.cdelt = [-0.1 / 3600, 0.1 / 3600]
    result = _model().observe(_scene(fits_wcs=FitsWCS.from_wcs(wcs)), rng=1)
    here = result.truth.fits_wcs.to_wcs().pixel_to_world(46, 46)        # middle of the LR pixel (15, 15)
    there = result.lr.fits_wcs.to_wcs().pixel_to_world(15, 15)
    assert here.separation(there).arcsec < 1e-3


@pytest.mark.parametrize("change, message", [
    ({"level": np.nan}, "not finite"),
    ({"side": 2}, "less than one LR pixel"),
    ({"instrument": EUCLID}, "VIS"),
])
def test_a_scene_that_does_not_fit_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        _model().observe(_scene(**change))


def test_a_star_plane_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="stars"):
        _model().observe(_scene(), stars=np.zeros((4, 4, 1)))


def test_a_noise_class_is_not_a_noise_model():
    with pytest.raises(TypeError, match="NoNoise"):
        _model(noise.NoNoise)


# -- noise ------------------------------------------------------------------ #

def test_no_noise_is_the_default():
    plain = _model().observe(_scene(level=3.0), rng=1).lr.data
    np.testing.assert_array_equal(plain, _model(noise.NoNoise()).observe(_scene(level=3.0), rng=2).lr.data)


def test_gaussian_noise_per_band():
    sigma = {"VIS": 10.0, "Y_E": 20.0, "J_E": 0.0, "H_E": 5.0}
    model = _model(noise.GaussianNoise(sigma), instrument=EUCLID)
    lr = model.observe(_scene(256, EUCLID), rng=1).lr.data
    np.testing.assert_allclose(lr.std(axis=(0, 1)), [sigma[name] for name in NAMES], rtol=0.03)
    with pytest.raises(ValueError, match="VIS"):
        _model(noise.GaussianNoise({"VIS": 1.0}), instrument=EUCLID).observe(_scene(instrument=EUCLID))
    with pytest.raises(ValueError, match="-1"):
        noise.GaussianNoise(-1.0)


def test_poisson_gaussian_noise_follows_the_band():
    model = _model(noise.PoissonGaussianNoise())
    blank = model.observe(_scene(600), rng=1).lr.data
    # Sky per LR pixel over the stack, and four read-outs.
    variance = 10 ** (-0.4 * (23.75 - 28.0)) * 0.3 ** 2 * 400.0 + 4 * 3.0 ** 2
    assert blank.mean() == pytest.approx(0.0, abs=1.0)
    assert blank.var() == pytest.approx(variance, rel=0.03)
    bright = model.observe(_scene(600, level=1000.0), rng=1).lr.data[40:-40, 40:-40]
    assert bright.var() == pytest.approx(variance + 9000.0, rel=0.03)


def test_mosaic_noise_is_correlated_and_repeats():
    model = _model(noise.MosaicNoise(), instrument=EUCLID)
    one, two = (model.observe(_scene(256, EUCLID), rng=7).lr.data for _ in range(2))
    np.testing.assert_array_equal(one, two)
    h_band = one[..., 3] - one[..., 3].mean()
    assert 0.6 < (h_band[1:] * h_band[:-1]).mean() / h_band.var() < 0.95


# -- artifacts -------------------------------------------------------------- #

def test_cosmic_rays_add_charge_along_tracks():
    lr = _model(parts=[artifacts.CosmicRays(rate=0.01, charge_e=1000.0)]).observe(_scene(300), rng=1).lr.data
    assert np.all(lr >= 0.0)
    assert lr.sum() == pytest.approx(0.01 * 100 ** 2 * 1000.0, rel=0.3)


def test_hot_pixels():
    lr = _model(parts=[artifacts.HotPixels(fraction=0.02)]).observe(_scene(300), rng=1).lr.data
    assert (lr > 0).mean() == pytest.approx(0.02, rel=0.3)


def test_blank_regions_are_the_same_in_all_bands():
    model = _model(parts=[artifacts.BlankRegions(count=5.0, side_pix=(5, 9))], instrument=EUCLID)
    blank = model.observe(_scene(128, EUCLID, level=1.0), rng=1).lr.data == 0.0
    assert 0 < blank[..., 0].sum() <= 20 * 81
    assert np.all(blank == blank[..., :1])


def test_saturation_looks_at_the_light_and_not_at_the_noise():
    scene = _scene()
    scene.data[46, 46] = 1e6
    mask = artifacts.SaturationMask(level_e=1e5)
    lr = _model(noise.GaussianNoise(50.0), [artifacts.HotPixels(0.1, charge_e=1e7), mask]).observe(
        scene, rng=1).lr.data[..., 0]
    signal = _model().observe(scene, rng=1).lr.data[..., 0]
    np.testing.assert_array_equal(lr == 0.0, signal >= 1e5)
    assert lr.max() > 1e5


def test_artifacts_run_in_list_order():
    scene = _scene(level=1.0)
    add, blank = artifacts.HotPixels(1.0), artifacts.SaturationMask(1e-3)
    assert not _model(parts=[add, blank]).observe(scene, rng=1).lr.data.any()
    assert _model(parts=[blank, add]).observe(scene, rng=1).lr.data.any()


def test_the_model_honors_the_probability():
    part = artifacts.HotPixels(1.0, prob=0.3)
    model = _model(parts=[part])
    hit = [bool(model.observe(_scene(9), rng=seed).lr.data.any()) for seed in range(200)]
    assert 0.2 < np.mean(hit) < 0.4
    with pytest.raises(ValueError, match="1.5"):
        _model(parts=[artifacts.HotPixels(1.0, prob=1.5)])


def test_parts_have_their_own_random_streams():
    scene = _scene(level=5.0)
    quiet = _model(noise.GaussianNoise(2.0)).observe(scene, rng=3).lr.data
    hot = _model(noise.GaussianNoise(2.0), [artifacts.HotPixels(0.05)]).observe(scene, rng=3).lr.data
    same = quiet == hot
    assert 0.9 < same.mean() < 1.0


@pytest.mark.parametrize("make", [
    lambda: artifacts.CosmicRays(rate=-1.0),
    lambda: artifacts.HotPixels(fraction=2.0),
    lambda: artifacts.BlankRegions(side_pix=(9, 5)),
    lambda: artifacts.SaturationMask(level_e=0.0),
    lambda: artifacts.CosmicRays(rate=1e-4, charge_e=-2.0),
])
def test_bad_artifact_settings_raise(make):
    with pytest.raises(ValueError, match="got"):
        make()


@dataclass(frozen=True)
class _Peek(artifacts.Artifact):
    """Keeps what it was shown."""

    seen: list
    prob: float = 1.0

    def draw(self, context, rng):
        self.seen.append(context)

    def apply(self, lr, drawn):
        return lr


def test_an_artifact_sees_signal_and_noise_level_but_cannot_change_them():
    peek = _Peek([])
    _model(noise.GaussianNoise(7.0), [peek]).observe(_scene(level=2.0), rng=1)
    context = peek.seen[0]
    assert context.noise_sigma_e[0] == pytest.approx(7.0, rel=0.1)
    assert context.signal[16, 16, 0] == pytest.approx(18.0, rel=1e-4)
    assert context.instrument is CAMERA
    with pytest.raises(ValueError):
        context.lr[0, 0, 0] = 1.0


def test_runs_with_the_core_dependencies_only():
    """Making and running the model must not import anything beyond numpy, scipy, astropy and numba."""
    script = """
import json, sys
for name in ('tensorflow', 'matplotlib', 'cv2', 'sklearn', 'pandas', 'photutils', 'astroquery', 'h5py',
             'fastapi', 'requests'):
    sys.modules[name] = None
import numpy as np
from euclid_polish.forward import EuclidForwardModel, ForwardModel, artifacts, noise
from euclid_polish.image import Image
from euclid_polish.psf import PSFModel
scene = Image(np.ones((64, 64, 4), np.float32), 0.05, ('VIS', 'Y_E', 'J_E', 'H_E'), is_clean=True)
one = ForwardModel(PSFModel.gaussian(), noise.MosaicNoise(), [artifacts.CosmicRays(1e-3)])
two = EuclidForwardModel(PSFModel.gaussian())
print(json.dumps([m.observe(scene, rng=1).lr.data.shape for m in (one, two)]))
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         cwd=Path(__file__).parents[1], check=False)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [[32, 32, 4]] * 2


# -- what a user's own PSF or noise model has to get right, and what it gets ---- #

TWO = Instrument(
    name="Two", lr_scale_arcsec=0.2, hr_scale_arcsec=0.1,
    bands=tuple(Band.simple(name, 0.2, psf_fwhm_arcsec=0.5, zeropoint_ab=28.0, exposure_time_s=100.0)
                for name in ("g", "r")))


class _Kernel(PSFModel):
    """Returns one kernel as it is, and records what it was asked for."""

    instrument = TWO

    def __init__(self, psf):
        self.psf = psf
        self.asked = []

    def sample(self, rng):
        return rng.random()

    def kernel(self, band, sample):
        self.asked.append((band, sample))
        return self.psf


def _even():
    y, x = np.indices((20, 20)) - 9.5
    return PSF.from_array(np.exp(-(x**2 + y**2) / 10.0), 0.1)


@pytest.mark.parametrize("psf", [
    PSF.gaussian(0.7), _even(), PSF(3.0 * PSF.gaussian(0.5, 0.1).data, 0.1)], ids=["scale", "even", "sum"])
def test_kernels_of_a_psf_model_are_put_on_the_grid(psf):
    """A dict of the same PSFs is corrected, so a model must be too."""
    scene = _scene(64, TWO)
    scene.data[20, 20] = 1e4
    stars = np.zeros_like(scene.data)
    stars[40, 40] = 1e5
    ours = ForwardModel(_Kernel(psf), instrument=TWO).observe(scene, stars=stars, rng=1)
    dict_form = ForwardModel({"g": psf, "r": psf}, instrument=TWO).observe(scene, stars=stars, rng=1)
    np.testing.assert_array_equal(ours.lr.data, dict_form.lr.data)
    assert ours.lr.data[..., 0].sum() == pytest.approx(1.1e5, rel=1e-2)


@pytest.mark.parametrize("psf, error, message", [
    (PSF(np.full((5, 5), np.nan), 0.1), ValueError, "band 'g' must have a finite, positive sum"),
    (PSF(np.zeros((5, 5)), 0.1), ValueError, "band 'g' must have a finite, positive sum"),
    (np.ones((5, 5)), TypeError, "band 'g' must be a PSF, got ndarray"),
], ids=["nan", "zero", "array"])
def test_unusable_kernels_of_a_psf_model_are_refused(psf, error, message):
    with pytest.raises(error, match=message):
        ForwardModel(_Kernel(psf), instrument=TWO).observe(_scene(instrument=TWO), rng=1)


def test_all_bands_of_a_scene_share_one_psf_sample():
    model = _Kernel(PSF.gaussian(0.5, 0.1))
    forward = ForwardModel(model, instrument=TWO)
    forward.observe(_scene(instrument=TWO), rng=1)
    forward.observe(_scene(instrument=TWO), rng=2)
    assert [band for band, _ in model.asked] == ["g", "r", "g", "r"]
    first, second = {sample for _, sample in model.asked[:2]}, {sample for _, sample in model.asked[2:]}
    assert len(first) == len(second) == 1 and first != second


class _SharedLevel(noise.NoiseModel):
    """Adds its state to every pixel, and counts the draws."""

    draws = 0

    def draw(self, shape, instrument, rng):
        self.draws += 1
        return 1.0 + rng.random()

    def apply(self, signal_e, band, state, rng):
        return signal_e + state


def test_all_bands_of_a_scene_share_one_noise_state():
    level = _SharedLevel()
    lr = _model(level, instrument=TWO).observe(_scene(instrument=TWO), rng=1).lr.data
    assert level.draws == 1
    assert lr.min() == lr.max() > 1.0


class _InPlace(noise.NoiseModel):
    def apply(self, signal_e, band, state, rng):
        signal_e += 1000.0
        return signal_e


def test_a_noise_model_cannot_change_the_signal():
    with pytest.raises(ValueError, match="read-only"):
        _model(_InPlace()).observe(_scene(), rng=1)
