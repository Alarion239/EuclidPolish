"""Scores of one image against another."""

from __future__ import annotations

import numpy as np


def psnr(image: np.ndarray, truth: np.ndarray, peak: float) -> float:
    """Peak signal-to-noise ratio over the rows and columns that both images have.

    Parameters
    ----------
    image, truth : ndarray, shape (H, W) or (H, W, C)
        Two images on one grid with a common origin. Their sides may differ.
    peak : float
        The signal of the ratio, in the unit of the images.

    Returns
    -------
    float, dB
        Computed in float64. Equal images give ``inf``.
    """
    rows, columns = (min(a, b) for a, b in zip(image.shape[:2], truth.shape[:2], strict=True))
    residual = np.asarray(image, np.float64)[:rows, :columns] - np.asarray(truth, np.float64)[:rows, :columns]
    mse = float(np.mean(residual ** 2))
    return float("inf") if mse == 0.0 else float(20.0 * np.log10(peak / np.sqrt(mse)))
