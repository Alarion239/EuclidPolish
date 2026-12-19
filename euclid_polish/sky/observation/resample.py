"""Enlarge an image by a whole factor.

The forward model does not need this, because every band is delivered at 0.10 arcsec and
:func:`~euclid_polish.sky.observation.noise.dithered_unit_noise` interpolates its own detector pixels.
The bilinear kernel is the one Euclid's mosaics are made with.

Pixel centers map as ``(j + 0.5) / factor - 0.5``. Beyond the edge of the array the nearest pixel counts.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.ndimage import zoom


def _validated_input(arr_2d: np.ndarray, factor: int) -> np.ndarray:
    """Return ``arr_2d`` as an array after checking its shape and the factor."""
    values = np.asarray(arr_2d)
    if values.ndim != 2:
        raise ValueError(f"arr_2d must be 2-D, got shape {values.shape}")
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    return values


@lru_cache(maxsize=16)
def _bilinear_coordinates(
    n_input: int,
    factor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower index, upper index and weight of the upper pixel along one axis."""
    position = (
        (np.arange(n_input * factor, dtype=np.float64) + 0.5) / factor - 0.5
    )
    lower_raw = np.floor(position).astype(np.int64)
    fraction = position - lower_raw
    lower = np.clip(lower_raw, 0, n_input - 1)
    upper = np.clip(lower_raw + 1, 0, n_input - 1)
    return lower, upper, fraction


def bilinear_upsample(arr_2d: np.ndarray, factor: int) -> np.ndarray:
    """Enlarge an image with bilinear interpolation.

    Parameters
    ----------
    arr_2d : ndarray, shape (H, W)
        Image.
    factor : int
        At least 1. With 1 the result is a copy.

    Returns
    -------
    ndarray, shape (H * factor, W * factor)
        Same dtype as the input. The values are interpolated, not divided by the new number of pixels.
    """
    values = _validated_input(arr_2d, factor)
    if factor == 1:
        return values.copy()

    height, width = values.shape
    x0, x1, weight_x = _bilinear_coordinates(width, factor)
    y0, y1, weight_y = _bilinear_coordinates(height, factor)
    work = values.astype(np.float64, copy=False)
    horizontal = (
        work[:, x0] * (1.0 - weight_x)
        + work[:, x1] * weight_x
    )
    output = (
        horizontal[y0, :] * (1.0 - weight_y[:, None])
        + horizontal[y1, :] * weight_y[:, None]
    )
    return output.astype(values.dtype, copy=False)


def cubic_upsample(arr_2d: np.ndarray, factor: int) -> np.ndarray:
    """Enlarge an image with a cubic spline.

    Parameters
    ----------
    arr_2d : ndarray, shape (H, W)
        Image.
    factor : int
        At least 1. With 1 the result is a copy.

    Returns
    -------
    ndarray, shape (H * factor, W * factor)
        Same dtype as the input. The spline can overshoot next to sharp edges.
    """
    values = _validated_input(arr_2d, factor)
    if factor == 1:
        return values.copy()
    return zoom(
        values,
        zoom=factor,
        order=3,
        mode="nearest",
        grid_mode=True,
    )


def upsample(
    arr_2d: np.ndarray,
    factor: int,
    kernel: Literal["bilinear", "cubic"] = "bilinear",
) -> np.ndarray:
    """Enlarge an image with the named kernel.

    Parameters
    ----------
    arr_2d : ndarray, shape (H, W)
        Image.
    factor : int
        At least 1. With 1 the result is a copy.
    kernel : {"bilinear", "cubic"}, optional
        :func:`bilinear_upsample` or :func:`cubic_upsample`.

    Returns
    -------
    ndarray, shape (H * factor, W * factor)
        Same dtype as the input.

    Raises
    ------
    ValueError
        If the kernel is unknown, the image is not 2-D or the factor is below 1.
    """
    if kernel == "bilinear":
        return bilinear_upsample(arr_2d, factor)
    if kernel == "cubic":
        return cubic_upsample(arr_2d, factor)
    raise ValueError(f"Unknown resample kernel {kernel!r}")
