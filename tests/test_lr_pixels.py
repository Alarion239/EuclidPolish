"""How the convolved HR plane becomes LR pixels: summed, or read at the LR pixel centers.

A measured kernel already contains the LR pixel. Summing HR pixels after the convolution applies that pixel
twice, so its stars come out too wide.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from scipy import ndimage

from euclid_polish.forward import ForwardModel
from euclid_polish.image import Image
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, PSFModel
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.observation import optics
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)

HR, LR = EUCLID.hr_scale_arcsec, EUCLID.lr_scale_arcsec
#: Width of the star in the closed-form check. The PSF with its pixel is then as wide as that of VIS mosaics.
FWHM_ARCSEC = 0.135
SIDE = 61


def star_in_pixels(count: int, step_arcsec: float, y_arcsec: float = 0.0, x_arcsec: float = 0.0,
                   sub: int = 20) -> np.ndarray:
    """A Moffat star of unit flux, integrated over square LR pixels that are ``step_arcsec`` apart."""
    beta = 3.0
    alpha = FWHM_ARCSEC / 2.0 / np.sqrt(2.0 ** (1.0 / beta) - 1.0)
    inside = ((np.arange(sub) + 0.5) / sub - 0.5) * LR
    points = ((np.arange(count) - count // 2) * step_arcsec)[:, None] + inside[None]
    y, x = points.ravel() - y_arcsec, points.ravel() - x_arcsec
    light = (beta - 1.0) / np.pi / alpha ** 2 * (1.0 + (y[:, None] ** 2 + x[None] ** 2) / alpha ** 2) ** -beta
    return light.reshape(count, sub, count, sub).sum((1, 3)) * (LR / sub) ** 2


def measured_kernel(side: int = SIDE) -> PSF:
    """The kernel that a perfect measurement on LR mosaics gives: pixel included, on the HR grid."""
    return PSF.from_array(star_in_pixels(side, HR), HR, contains_pixel=True)


def width_and_peak(stamp: np.ndarray) -> tuple[float, float]:
    """Gaussian-weighted rms width in pixels, and peak, of a star."""
    y, x = np.indices(stamp.shape, float)
    radius2 = (y - stamp.shape[0] // 2) ** 2 + (x - stamp.shape[1] // 2) ** 2
    weight = stamp * np.exp(-0.5 * radius2 / 1.5 ** 2)
    cy, cx = (weight * y).sum() / weight.sum(), (weight * x).sum() / weight.sum()
    width = np.sqrt((weight * ((y - cy) ** 2 + (x - cx) ** 2)).sum() / weight.sum() / 2)
    return float(width), float(stamp.max())


def scene_of(plane: np.ndarray) -> Image:
    """A scene with the same plane in every band."""
    return Image(np.repeat(np.asarray(plane, np.float32)[..., None], 4, axis=-1), HR, EUCLID.band_names,
                 is_clean=True)


def simulator(psf: object = None, **settings: object) -> ObservationSimulator:
    """A simulator without noise and saturation."""
    config = ObservationSimulatorConfig(
        add_noise=False, add_artifacts=False, add_saturation=False, **settings)  # type: ignore[arg-type]
    return ObservationSimulator(psf=dict.fromkeys(EUCLID.band_names, psf or measured_kernel()), config=config)


@pytest.mark.parametrize("offset", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("as_star", [True, False])
def test_centers_give_the_true_star_and_sums_a_wide_one(offset, as_star):
    """Against the closed form, reading at the centers is right to 1% and the sum is too wide and too low."""
    n = 64
    plane = np.zeros((n, n), np.float32)
    row, column = n // 2 + offset[0], n // 2 + offset[1]
    plane[row, column] = 1.0
    # The HR pixel sits a quarter LR pixel off the center of its LR pixel.
    truth = star_in_pixels(n // 2 + 1, LR, (offset[0] - 0.5) * HR, (offset[1] - 0.5) * HR)[:n // 2, :n // 2]
    got = {}
    for how in ("sum", "center"):
        sim = simulator(lr_pixels=how)
        zero = np.zeros_like(plane)
        lr, _ = sim.process(scene_of(zero if as_star else plane), np.random.default_rng(0),
                            star_hr_4ch=scene_of(plane).data if as_star else None)
        got[how] = width_and_peak(np.asarray(lr.data[..., 0], float))
    true_width, true_peak = width_and_peak(truth)
    assert got["center"][0] == pytest.approx(true_width, rel=0.01)
    assert got["center"][1] == pytest.approx(true_peak, rel=0.015)
    assert got["sum"][0] > 1.03 * true_width
    assert got["sum"][1] < 0.93 * true_peak


def test_centers_keep_the_flux():
    plane = np.zeros((96, 96), np.float32)
    plane[47, 50] = 1000.0
    lr, _ = simulator(lr_pixels="center").process(scene_of(plane), np.random.default_rng(0))
    assert float(lr.data[..., 0].sum()) == pytest.approx(1000.0, rel=2e-3)


@pytest.mark.parametrize("factor", [2, 3, 4])
def test_the_filter_equals_a_cubic_shift_and_decimation(factor):
    """The strided filter gives the pixels of scipy's cubic spline read at the LR pixel centers."""
    rng = np.random.default_rng(3)
    plane = rng.random((70 * factor // 2 * 2, 66 * factor // 2 * 2))
    margin = optics.center_margin(factor)
    padded = np.pad(plane, margin)
    shift = -(factor - 1) / 2.0
    spline = ndimage.shift(np.pad(plane, 40), (shift, shift), order=3)[40:-40, 40:-40]
    expected = factor ** 2 * spline[::factor, ::factor]
    got = optics.read_at_centers(padded, factor)
    assert got.shape == (plane.shape[0] // factor, plane.shape[1] // factor)
    # scipy starts its spline at the edge of the padding, which is out of reach here.
    np.testing.assert_allclose(got, expected, atol=3e-6 * factor ** 2)


def test_centers_are_right_at_the_field_edge():
    """A field reads the same pixels as the inner part of a larger field, up to its first row."""
    rng = np.random.default_rng(5)
    small = rng.random((48, 48)).astype(np.float32)
    large = np.pad(small, 32)
    psf = measured_kernel(31)
    sim = simulator(psf, lr_pixels="center")
    inner, _ = sim.process(scene_of(large), np.random.default_rng(0))
    alone, _ = sim.process(scene_of(small), np.random.default_rng(0))
    np.testing.assert_allclose(alone.data, inner.data[16:-16, 16:-16], atol=2e-5)


def test_sum_is_the_default_and_bit_identical():
    rng = np.random.default_rng(1)
    scene = scene_of(rng.random((64, 64)) * 100.0)
    stars = np.zeros((64, 64, 4), np.float32)
    stars[20, 21] = 5e4
    settings = {"psf_warp_prob": 1.0, "psf_warp_alpha_max": 5.0}
    kernels = dict.fromkeys(EUCLID.band_names, measured_kernel())
    out, states = [], []
    for extra in ({}, {"lr_pixels": "sum"}):
        generator = np.random.default_rng(9)
        config = ObservationSimulatorConfig(**settings, **extra)
        lr, _ = ObservationSimulator(psf=kernels, config=config).process(
            scene, generator, star_hr_4ch=stars)
        out.append(lr.data)
        states.append(generator.bit_generator.state)
    np.testing.assert_array_equal(out[0], out[1])
    assert states[0] == states[1]


def test_centers_draw_no_random_number():
    scene = scene_of(np.ones((64, 64)))
    states = []
    for how in ("sum", "center"):
        generator = np.random.default_rng(9)
        ObservationSimulator(
            psf=dict.fromkeys(EUCLID.band_names, measured_kernel()),
            config=ObservationSimulatorConfig(lr_pixels=how)).process(scene, generator)
        states.append(generator.bit_generator.state)
    assert states[0] == states[1]


def test_a_kernel_of_the_optics_alone_is_summed(caplog):
    """A Gaussian has no pixel in it, so reading it at the centers would leave the pixel out."""
    plane = np.zeros((64, 64), np.float32)
    plane[31, 32] = 1.0
    optics_only = PSF.gaussian(0.16, HR)
    assert not optics.contains_lr_pixel(optics_only)
    assert optics.contains_lr_pixel(measured_kernel())
    assert optics.contains_lr_pixel(PSF(np.ones((3, 3), np.float32) / 9, HR, oversampling=2))
    with caplog.at_level(logging.INFO):
        center = simulator(optics_only, lr_pixels="center")
    assert "VIS" in caplog.text and "sum" in caplog.text
    a, _ = center.process(scene_of(plane), np.random.default_rng(0))
    b, _ = simulator(optics_only, lr_pixels="sum").process(scene_of(plane), np.random.default_rng(0))
    np.testing.assert_array_equal(a.data, b.data)


def test_a_kernel_that_does_not_say_whether_it_holds_the_pixel_is_refused():
    """A guess would leave the pixel out of an optical model, or apply it twice to a measured kernel."""
    unknown = PSF.from_array(measured_kernel().data, HR)
    simulator(unknown, lr_pixels="sum")
    with pytest.raises(ValueError, match="contains_pixel="):
        simulator(unknown, lr_pixels="center")
    bands = dict.fromkeys(EUCLID.band_names, unknown)
    with pytest.raises(ValueError, match="contains_pixel="):
        ForwardModel(bands, lr_pixels="center").observe(scene_of(np.zeros((64, 64))), rng=0)
    optical = PSF.from_array(unknown.data, HR, contains_pixel=False)
    np.testing.assert_array_equal(
        *(simulator(optical, lr_pixels=how).process(scene_of(np.eye(64)), np.random.default_rng(0))[0].data
          for how in ("sum", "center")))


def test_the_rule_holds_per_band():
    """A measured VIS kernel beside a Gaussian H: only VIS is read at the centers."""
    kernels = {**dict.fromkeys(EUCLID.band_names, PSF.gaussian(0.45, HR)), "VIS": measured_kernel()}
    plane = np.zeros((64, 64), np.float32)
    plane[31, 32] = 1.0
    out = {}
    for how in ("sum", "center"):
        config = ObservationSimulatorConfig(add_noise=False, add_saturation=False, lr_pixels=how)
        out[how] = ObservationSimulator(psf=kernels, config=config).process(
            scene_of(plane), np.random.default_rng(0))[0].data
    assert out["center"][..., 0].max() > 1.05 * out["sum"][..., 0].max()
    np.testing.assert_array_equal(out["center"][..., 1:], out["sum"][..., 1:])


def test_the_mean_of_a_set_and_a_warped_kernel_keep_the_rule():
    pset = PSFSet.from_psfs([PSF.gaussian(0.16, HR, size=65), PSF.gaussian(0.18, HR, size=65)])
    assert not optics.contains_lr_pixel(pset.mean())
    warped = pset.apply_sample(pset.draw_sample(
        np.random.default_rng(0), use_unrotated_prob=0.0, warp_prob=1.0, warp_alpha_max=5.0))
    assert not optics.contains_lr_pixel(warped)
    assert not optics.contains_lr_pixel(PSFModel.gaussian().kernel("VIS", None))


def test_light_of_off_field_stars_reaches_the_edge_pixels():
    """A star just outside the field gives the same edge pixels as in a field that holds it."""
    psf = measured_kernel(31)
    margin = optics.center_margin(2)
    shape = (40, 40)
    flux_e = np.array([100.0])
    outside = optics.stamp_kernels(shape, np.array([-2]), np.array([11]), flux_e, psf, margin=margin)
    large = optics.stamp_kernels((104, 104), np.array([30]), np.array([43]), flux_e, psf, margin=margin)
    np.testing.assert_allclose(
        optics.read_at_centers(outside, 2), optics.read_at_centers(large, 2)[16:36, 16:36], atol=1e-5)


def test_forward_model_of_parts_reads_centers():
    plane = np.zeros((64, 64), np.float32)
    plane[31, 32] = 1.0
    psf = dict.fromkeys(EUCLID.band_names, measured_kernel())
    expected, _ = simulator(lr_pixels="center").process(scene_of(plane), np.random.default_rng(0))
    observed = ForwardModel(psf, lr_pixels="center").observe(scene_of(plane), rng=0)
    np.testing.assert_array_equal(observed.lr.data, expected.data)
    assert "lr_pixels='center'" in repr(ForwardModel(psf, lr_pixels="center"))
    assert "lr_pixels" not in repr(ForwardModel(psf))


def test_an_unknown_choice_is_named():
    with pytest.raises(ValueError, match="'sum' or 'center'"):
        ObservationSimulatorConfig(lr_pixels="mean")
    with pytest.raises(ValueError, match="'sum' or 'center'"):
        ForwardModel(measured_kernel(), lr_pixels="mean")
