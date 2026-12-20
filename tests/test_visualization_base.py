"""The gray levels of the preview images."""

from __future__ import annotations

import numpy as np

from euclid_polish.visualization.base import grayscale_norm


def test_gray_levels_follow_the_asinh_of_the_positive_flux():
    image = np.arange(-20.0, 101.0).reshape(11, 11)
    gray = grayscale_norm(image)
    bend = np.percentile(np.arange(1.0, 101.0, dtype=np.float32), 90)
    stretched = np.arcsinh(np.clip(image, 0, None).astype(np.float32) / bend)
    low, high = np.percentile(stretched, [0.5, 99.5])
    np.testing.assert_allclose(gray, np.clip((stretched - low) / (high - low), 0, 1), rtol=1e-6)
    assert gray.min() == 0 and gray.max() == 1
    assert (gray[image <= 0] == 0).all()


def test_an_image_without_contrast_is_black():
    assert (grayscale_norm(np.zeros((4, 4))) == 0).all()
    assert (grayscale_norm(np.full((4, 4), 7.0)) == 0).all()
