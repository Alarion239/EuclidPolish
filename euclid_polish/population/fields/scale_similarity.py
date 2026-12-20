"""How two sets of fields share their variance between angular scales."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from euclid_polish.population.fields.bootstrap import (
    SCALE_BOOTSTRAPS,
    cluster_bootstrap_indices,
    json_curve,
    parent_groups,
)


def _normalise_scale_curve(values: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Return a unit-integral 2-D variance density over logarithmic k."""
    curve = np.asarray(values, dtype=np.float64)
    variance_density = k**2 * curve
    valid = np.isfinite(variance_density) & (variance_density >= 0) & (k > 0)
    out = np.full_like(variance_density, np.nan)
    if np.count_nonzero(valid) < 2:
        return out
    integral = float(np.trapezoid(variance_density[valid], np.log(k[valid])))
    if not np.isfinite(integral) or integral <= 0:
        return out
    out[valid] = variance_density[valid] / integral
    return out


def scale_similarity(
    synthetic_rows: list[np.ndarray],
    real_rows: list[np.ndarray],
    k: np.ndarray,
    *,
    seed: int,
    synthetic_parents: Sequence[str] | None = None,
    real_parents: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare scale allocation using independent parents as sample units."""
    if synthetic_parents is None:
        synthetic_parents = [f"synthetic-{index}" for index in range(
            len(synthetic_rows)
        )]
    if real_parents is None:
        real_parents = [f"real-{index}" for index in range(len(real_rows))]
    synthetic = np.stack(synthetic_rows)
    real = np.stack(real_rows)
    if len(synthetic) != len(synthetic_parents):
        raise ValueError("synthetic row and parent-id counts differ")
    if len(real) != len(real_parents):
        raise ValueError("real row and parent-id counts differ")
    synthetic_parent_count = len(parent_groups(synthetic_parents))
    real_parent_count = len(parent_groups(real_parents))
    synthetic_shapes = np.stack([
        _normalise_scale_curve(row, k) for row in synthetic
    ])
    real_shapes = np.stack([
        _normalise_scale_curve(row, k) for row in real
    ])

    def representative(rows: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(rows, axis=0)
        return _normalise_scale_curve(median / k**2, k)

    def total_variance(row: np.ndarray) -> float:
        density = k**2 * row
        valid = np.isfinite(density) & (density >= 0) & (k > 0)
        if np.count_nonzero(valid) < 2:
            return math.nan
        return float(np.trapezoid(density[valid], np.log(k[valid])))

    synthetic_total = np.asarray(
        [total_variance(row) for row in synthetic], dtype=np.float64
    )
    real_total = np.asarray(
        [total_variance(row) for row in real], dtype=np.float64
    )

    def compare(
        synthetic_shape: np.ndarray,
        real_shape: np.ndarray,
        synthetic_variance: float,
        real_variance: float,
    ) -> tuple[np.ndarray, float, float]:
        valid = (
            np.isfinite(synthetic_shape)
            & np.isfinite(real_shape)
            & (synthetic_shape > 0)
            & (real_shape > 0)
        )
        ratio = np.full_like(k, np.nan)
        ratio[valid] = np.log10(
            synthetic_shape[valid] / real_shape[valid]
        )
        overlap = (
            float(np.trapezoid(
                np.sqrt(synthetic_shape[valid] * real_shape[valid]),
                np.log(k[valid]),
            ))
            if np.count_nonzero(valid) >= 2 else math.nan
        )
        variance_ratio = (
            synthetic_variance / real_variance
            if np.isfinite(synthetic_variance)
            and np.isfinite(real_variance)
            and real_variance > 0 else math.nan
        )
        return ratio, float(np.clip(overlap, 0.0, 1.0)), variance_ratio

    synthetic_shape = representative(synthetic_shapes)
    real_shape = representative(real_shapes)
    ratio, overlap, variance_ratio = compare(
        synthetic_shape,
        real_shape,
        float(np.nanmedian(synthetic_total)),
        float(np.nanmedian(real_total)),
    )

    rng = np.random.default_rng(seed)
    ratio_boot = np.full((SCALE_BOOTSTRAPS, len(k)), np.nan)
    overlap_boot = np.full(SCALE_BOOTSTRAPS, np.nan)
    variance_boot = np.full(SCALE_BOOTSTRAPS, np.nan)
    for index in range(SCALE_BOOTSTRAPS):
        synthetic_indices = cluster_bootstrap_indices(
            synthetic_parents, rng,
        )
        real_indices = cluster_bootstrap_indices(real_parents, rng)
        boot_ratio, boot_overlap, boot_variance = compare(
            representative(synthetic_shapes[synthetic_indices]),
            representative(real_shapes[real_indices]),
            float(np.nanmedian(synthetic_total[synthetic_indices])),
            float(np.nanmedian(real_total[real_indices])),
        )
        ratio_boot[index] = boot_ratio
        overlap_boot[index] = boot_overlap
        variance_boot[index] = boot_variance

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratio_p16 = np.nanpercentile(ratio_boot, 16, axis=0)
        ratio_p84 = np.nanpercentile(ratio_boot, 84, axis=0)
    return {
        "k": k.tolist(),
        "log_shape_ratio": {
            "median": json_curve(ratio),
            "p16": json_curve(ratio_p16),
            "p84": json_curve(ratio_p84),
        },
        "overlap": {
            "median": overlap,
            "p16": float(np.nanpercentile(overlap_boot, 16)),
            "p84": float(np.nanpercentile(overlap_boot, 84)),
        },
        "variance_ratio": {
            "median": variance_ratio,
            "p16": float(np.nanpercentile(variance_boot, 16)),
            "p84": float(np.nanpercentile(variance_boot, 84)),
        },
        "bootstrap": {
            "draws": SCALE_BOOTSTRAPS,
            "unit": "parent cluster",
            "synthetic_parents": synthetic_parent_count,
            "real_parents": real_parent_count,
        },
        "x_label": "angular frequency (cycles / arcsec)",
        "y_label": "log₁₀ synthetic / real normalized scale power",
    }
