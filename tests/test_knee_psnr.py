"""Knee-independent PSNR: the metric and its integral."""

import numpy as np
import pytest

from euclid_polish_lab.eval.knee_psnr import (
    KNEE_GRID_E,
    integrated_psnr,
    knee_psnr,
    stretched_truth,
)


def test_knee_grid_spans_0p1_to_1e4():
    assert KNEE_GRID_E[0] == 0.1 and KNEE_GRID_E[-1] == 10000.0
    assert list(KNEE_GRID_E) == sorted(KNEE_GRID_E)


def test_knee_psnr_matches_the_closed_form_per_band():
    truth = np.zeros((4, 4, 2), np.float32)
    pred = np.full((4, 4, 2), 50.0, np.float32)
    pred[..., 1] = 5.0
    knees = (1.0, 100.0)
    curve = knee_psnr(pred, truth, knees=knees, peak_e=1e5)
    assert curve.shape == (2, 2)
    for k, q in enumerate(knees):
        for b, value in enumerate((50.0, 5.0)):
            expected = 10 * np.log10(np.arcsinh(1e5 / q) ** 2 / np.arcsinh(value / q) ** 2)
            assert curve[k, b] == pytest.approx(expected, rel=1e-5)
    reused = knee_psnr(pred, truth, knees=knees, peak_e=1e5,
                       truth_asinh=stretched_truth(truth, knees))
    np.testing.assert_allclose(reused, curve)


def test_integrated_psnr_is_the_mean_over_log_knee():
    knees = (1.0, 10.0, 100.0)
    assert integrated_psnr(np.array([30.0, 30.0, 30.0]), knees) == pytest.approx(30.0)
    # Linear in log10(knee) -> the mean equals the midpoint value.
    assert integrated_psnr(np.array([10.0, 20.0, 30.0]), knees) == pytest.approx(20.0)
    per_band = integrated_psnr(np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]), knees)
    np.testing.assert_allclose(per_band, [1.0, 2.0])
    with pytest.raises(ValueError):
        integrated_psnr(np.zeros(4), knees)
