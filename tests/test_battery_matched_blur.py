"""Smoothing the outputs of networks with different targets to one resolution, and errors from the scatter
between fields (euclid_polish_lab/eval/battery: matched_blur, jackknife)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from euclid_polish.training.settings import setting_default
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab.eval.battery import matched_blur
from euclid_polish_lab.eval.battery.jackknife import estimate, leave_one_out
from euclid_polish_lab.eval.battery.matched_blur import missing_kernel, to_common_width, trained_target_fwhm
from euclid_polish_lab.eval.knee_psnr import knee_psnr

WIDTHS = (0.0, 0.066, 0.10)
COMMON = 0.10
SIDE = 220


def _scene(seed: int = 0) -> np.ndarray:
    """Point sources over five decades of light, some at the border."""
    rng = np.random.default_rng(seed)
    scene = np.zeros((SIDE, SIDE, 4), np.float32)
    for flux in np.logspace(1.5, 6, 40):
        scene[rng.integers(SIDE), rng.integers(SIDE)] += flux * np.array([1.0, 0.1, 0.12, 0.11])
    scene[0, 0] = scene[SIDE - 1, 7] = scene[90, 0] = 5000.0
    return scene


# --------------------------------------------------------------------------- #
# the blur
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("trained", WIDTHS)
def test_a_perfect_network_is_perfect_at_the_common_width_too(trained):
    """Edges included: the border pixels hold point sources."""
    scene = _scene()
    truth = blur_target_array(scene, COMMON)
    output = to_common_width(blur_target_array(scene, trained), trained, COMMON)
    np.testing.assert_allclose(output, truth, rtol=3e-6, atol=2e-6 * scene.max())
    assert knee_psnr(output, truth, knees=(1.0, 100.0)).min() > 115


def test_the_sampled_gaussian_of_the_quadrature_difference_would_be_wrong():
    """Why the missing blur is not simply that Gaussian: it leaves a star 11% too high."""
    star = np.zeros((41, 41, 1), np.float32)
    star[20, 20] = 1e4
    truth = blur_target_array(star, COMMON)
    target = blur_target_array(star, 0.066)
    simple = blur_target_array(target, math.sqrt(COMMON ** 2 - 0.066 ** 2))
    assert simple.max() / truth.max() == pytest.approx(1.114, abs=0.002)
    assert to_common_width(target, 0.066, COMMON).max() / truth.max() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(("trained", "nominal"), [(0.0, 0.10), (0.066, 0.0751), (0.0999, 0.0045), (0.10, 0.0)])
def test_the_missing_kernel_keeps_the_light_and_has_nearly_the_nominal_width(trained, nominal):
    kernel = missing_kernel(trained, COMMON)
    assert kernel.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(kernel, kernel[::-1], atol=1e-15)
    assert matched_blur.missing_fwhm(trained, COMMON) == pytest.approx(nominal, abs=5e-5)
    x = np.arange(len(kernel)) - len(kernel) // 2
    fwhm = 2.3548 * math.sqrt(max((kernel * x ** 2).sum(), 0.0)) * 0.05
    assert fwhm == pytest.approx(nominal, abs=0.003)


def test_the_blur_acts_on_electrons_and_keeps_the_light_of_a_star():
    star = np.zeros((61, 61, 4), np.float32)
    star[30, 30] = [1e5, 300.0, 30.0, 3.0]
    out = to_common_width(blur_target_array(star, 0.066), 0.066, COMMON)
    np.testing.assert_allclose(out.sum((0, 1)), star[30, 30], rtol=1e-6)
    double = to_common_width(2 * star, 0.0, COMMON)
    np.testing.assert_allclose(double, 2 * to_common_width(star, 0.0, COMMON), rtol=1e-12)


def test_a_wider_target_than_the_common_one_is_refused():
    with pytest.raises(ValueError, match="at least 0.13"):
        to_common_width(np.zeros((40, 40, 1)), 0.13, COMMON)


# --------------------------------------------------------------------------- #
# the width of a network's target
# --------------------------------------------------------------------------- #

def _origin(folder, **fields) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "origin.json").write_text(json.dumps(fields), encoding="utf-8")
    return str(folder)


def test_the_width_comes_from_origin_json(tmp_path):
    assert trained_target_fwhm(_origin(tmp_path / "a", target_psf_fwhm_arcsec=0.0)) == (0.0, True)
    assert trained_target_fwhm(_origin(tmp_path / "b", target_psf_fwhm_arcsec=0.1)) == (0.1, True)
    old = trained_target_fwhm(_origin(tmp_path / "c", op="add"))
    assert old == (setting_default("target_psf_fwhm_arcsec"), False)


def test_an_unknown_width_is_an_error_and_not_a_guess(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        trained_target_fwhm(_origin(tmp_path / "a", target_psf_fwhm_arcsec=None, data={}))
    (tmp_path / "b").mkdir()
    with pytest.raises(ValueError, match="no origin.json"):
        trained_target_fwhm(str(tmp_path / "b"))


# --------------------------------------------------------------------------- #
# the jackknife
# --------------------------------------------------------------------------- #

def test_the_jackknife_of_a_mean_is_its_standard_error():
    x = np.random.default_rng(0).normal(size=(12, 3))
    value, error = estimate(leave_one_out(x) / leave_one_out(np.ones(12))[:, None])
    np.testing.assert_allclose(value, x.mean(0))
    np.testing.assert_allclose(error, x.std(0, ddof=1) / np.sqrt(12))


def test_differences_taken_field_by_field_lose_what_the_fields_share():
    rng = np.random.default_rng(1)
    shared, n = 10 * rng.normal(size=30), leave_one_out(np.ones(30))
    a, b = (leave_one_out(shared + 0.1 * rng.normal(size=30)) / n for _ in range(2))
    assert estimate(a - b)[1] < 0.05 * estimate(a)[1]
    assert np.isnan(estimate(leave_one_out(np.ones((1, 2))))[1]).all()
