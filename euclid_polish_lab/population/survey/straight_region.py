"""Fit of a straight magnitude law to the widest straight region of measured number counts."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StraightRegionFit:
    """Selected consecutive straight region plus its fitted law diagnostics."""

    start: int
    stop: int
    slope: float
    intercept: float
    covariance: np.ndarray
    r_squared: float
    rms: float


def _weighted_line(
    x: np.ndarray, y: np.ndarray, sigma: np.ndarray,
) -> tuple[float, float, np.ndarray, float, float]:
    design = np.column_stack([x, np.ones(x.size, dtype=np.float64)])
    weight = 1.0 / np.maximum(np.asarray(sigma, dtype=np.float64), 1e-8) ** 2
    normal = design.T @ (weight[:, None] * design)
    covariance = np.linalg.inv(normal)
    coefficients = covariance @ (design.T @ (weight * y))
    fitted = design @ coefficients
    residual = y - fitted
    mean = float(np.mean(y))
    total = float(np.sum((y - mean) ** 2))
    error = float(np.sum(residual ** 2))
    r_squared = 1.0 - error / total if total > 1e-20 else 1.0
    dof = max(1, x.size - 2)
    covariance = covariance * (float(np.sum(weight * residual ** 2)) / dof)
    return (
        float(coefficients[0]), float(coefficients[1]), covariance,
        float(r_squared), float(np.sqrt(np.mean(residual ** 2))),
    )


def fit_straight_region(
    magnitude: np.ndarray,
    density: np.ndarray,
    density_sigma: np.ndarray,
    *,
    minimum_span_mag: float,
    minimum_r_squared: float,
) -> StraightRegionFit:
    """Select the widest consecutive positive-count straight region."""
    x = np.asarray(magnitude, dtype=np.float64)
    d = np.asarray(density, dtype=np.float64)
    ds = np.asarray(density_sigma, dtype=np.float64)
    if x.ndim != 1 or d.shape != x.shape or ds.shape != x.shape:
        raise ValueError("straight-region arrays must be aligned vectors")
    valid = np.isfinite(x) & np.isfinite(d) & np.isfinite(ds) & (d > 0.0) & (ds > 0.0)
    indices = np.flatnonzero(valid)
    if indices.size < 3:
        raise ValueError("too few positive bins for a straight magnitude fit")
    typical_step = float(np.median(np.diff(x[indices])))
    best: tuple[tuple[float, float, int], StraightRegionFit] | None = None
    for left in range(indices.size - 2):
        for right in range(left + 3, indices.size + 1):
            selected = indices[left:right]
            if np.any(np.diff(selected) != 1):
                break
            xx = x[selected]
            span = float(xx[-1] - xx[0])
            if span + 0.51 * typical_step < float(minimum_span_mag):
                continue
            yy = np.log10(d[selected])
            sigma_log = ds[selected] / (d[selected] * math.log(10.0))
            slope, intercept, covariance, r_squared, rms = _weighted_line(
                xx, yy, sigma_log,
            )
            if slope <= 0.0 or r_squared < float(minimum_r_squared):
                continue
            fit = StraightRegionFit(
                start=int(selected[0]), stop=int(selected[-1] + 1),
                slope=slope, intercept=intercept, covariance=covariance,
                r_squared=r_squared, rms=rms,
            )
            rank = (span, -rms, selected.size)
            if best is None or rank > best[0]:
                best = (rank, fit)
    if best is None:
        raise ValueError(
            "no consecutive magnitude window passes the straight-line quality gate"
        )
    return best[1]
