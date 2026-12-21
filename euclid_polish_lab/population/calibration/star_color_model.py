"""The ``color_model`` section of the star prior, built from selected Q1 point-source rows."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from euclid_polish.sky.generation.priors._codec import array_sha256, encode_array
from euclid_polish.sky.generation.stellar_sed import STAR_COLOR_MODEL_KIND

#: Width of the magnitude bins that play the forest leaves' role.
STAR_COLOR_BIN_WIDTH_MAG = 0.5
#: Minimum PHZ star weight a bin needs to be sampled on its own.
STAR_COLOR_MIN_BIN_WEIGHT = 25.0
#: Modeled colors, in payload order.
STAR_COLOR_NAMES = ("vis_y", "y_j", "j_h")


def _populated_bin_sources(bin_weight: np.ndarray, min_weight: float) -> np.ndarray:
    """Each bin's own index if populated, else its nearest populated bin."""
    populated = np.flatnonzero(bin_weight >= min_weight)
    if not populated.size:
        raise ValueError("no stellar colour bin reaches the minimum star weight")
    index = np.arange(bin_weight.size)
    nearest = np.abs(index[:, None] - populated[None, :]).argmin(axis=1)
    return populated[nearest].astype(np.int32)


def build_star_color_model(
    magnitude: np.ndarray,
    color: np.ndarray,
    mag_sigma: np.ndarray,
    weight: np.ndarray,
    *,
    mag_bright: float,
    mag_faint: float,
    bin_width: float = STAR_COLOR_BIN_WIDTH_MAG,
    min_bin_weight: float = STAR_COLOR_MIN_BIN_WEIGHT,
) -> dict[str, Any]:
    """The ``color_model`` payload section from selected Q1 point-source rows.

    ``magnitude`` is each row's VIS PSF magnitude, ``color`` its measured
    (VIS−Y, Y−J, J−H) (shape (n, 3)), ``mag_sigma`` its VIS/Y/J/H magnitude
    errors (shape (n, 4); :func:`color_noise_covariance`), and ``weight`` its
    PHZ star probability.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    color = np.asarray(color, dtype=np.float64)
    mag_sigma = np.asarray(mag_sigma, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    count = magnitude.size
    if not (
        magnitude.ndim == 1 and color.shape == (count, 3)
        and mag_sigma.shape == (count, 4) and weight.shape == (count,)
    ):
        raise ValueError("stellar colour rows have inconsistent shapes")
    if not (
        np.all(np.isfinite(magnitude)) and np.all(np.isfinite(color))
        and np.all(np.isfinite(mag_sigma)) and np.all(mag_sigma >= 0.0)
        and np.all(np.isfinite(weight)) and np.all(weight > 0.0)
    ):
        raise ValueError("stellar colour rows must be finite with positive weights")
    bin_count = int(round((mag_faint - mag_bright) / bin_width))
    if bin_count < 1 or not math.isclose(
        mag_bright + bin_count * bin_width, mag_faint, abs_tol=1e-9,
    ):
        raise ValueError("stellar colour range must divide into whole bins")
    edges = mag_bright + bin_width * np.arange(bin_count + 1)
    row_bin = np.clip(
        np.searchsorted(edges, magnitude, side="right") - 1, 0, bin_count - 1,
    ).astype(np.int32)
    bin_weight = np.bincount(row_bin, weights=weight, minlength=bin_count)
    sources = _populated_bin_sources(bin_weight, min_bin_weight)
    return {
        "kind": STAR_COLOR_MODEL_KIND,
        "color_space": "ab_colors_vis_y_y_j_j_h",
        "deconvolution": "one-component extreme deconvolution of the three "
        "colours jointly within each 0.5-mag bin (full covariance)",
        "color_names": list(STAR_COLOR_NAMES),
        "magnitude_edges": edges.tolist(),
        "bin_weight": bin_weight.tolist(),
        "bin_source": sources.tolist(),
        "min_bin_weight": float(min_bin_weight),
        "row_count": int(count),
        "rows": {
            "bin_zlib_base64": encode_array(row_bin, "<i4"),
            "bin_sha256": array_sha256(row_bin, "<i4"),
            "color_zlib_base64": encode_array(color, "<f8"),
            "color_sha256": array_sha256(color, "<f8"),
            "mag_sigma_zlib_base64": encode_array(mag_sigma, "<f8"),
            "mag_sigma_sha256": array_sha256(mag_sigma, "<f8"),
            "weight_zlib_base64": encode_array(weight, "<f8"),
            "weight_sha256": array_sha256(weight, "<f8"),
        },
    }
