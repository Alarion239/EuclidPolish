"""How two sets of fields share their variance between angular scales."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import finite_list
from euclid_polish_lab.population.fields.bootstrap import BOOTSTRAP_DRAWS, ParentClusters


@dataclass(frozen=True)
class ScaleAllocation:
    """The share of the variance per log scale (its integral is 1), and the variance itself."""

    shape: np.ndarray
    variance: float


class _PowerSet:
    """The power spectra of one set of fields."""

    def __init__(self, rows: Sequence[np.ndarray], parent_ids: Sequence[str], k: np.ndarray) -> None:
        self.clusters = ParentClusters(parent_ids)
        self._k = k
        self._shapes = np.stack([_unit_variance(row, k) for row in rows])
        self._variances = np.asarray([_variance(row, k) for row in rows], dtype=np.float64)

    def typical(self, fields: np.ndarray | slice = slice(None)) -> ScaleAllocation:
        """The median allocation and variance of some of the fields."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(self._shapes[fields], axis=0)
        return ScaleAllocation(
            _unit_variance(median / self._k**2, self._k), float(np.nanmedian(self._variances[fields])))


@dataclass(frozen=True)
class _Comparison:
    log_ratio: np.ndarray
    overlap: float
    variance_ratio: float


def scale_similarity(
    synthetic_rows: Sequence[np.ndarray],
    real_rows: Sequence[np.ndarray],
    k: np.ndarray,
    *,
    seed: int,
    synthetic_parents: Sequence[str],
    real_parents: Sequence[str],
) -> dict[str, Any]:
    """Compare two sets of power spectra by shape; the intervals resample the parents of the fields.

    Parameters
    ----------
    synthetic_rows, real_rows : sequence of numpy.ndarray
        One radially averaged power spectrum per field, at the frequencies ``k``.
    k : numpy.ndarray
        Angular frequencies in cycles per arcsecond.
    seed : int
        Seed of the resampling.
    synthetic_parents, real_parents : sequence of str
        The parent of each field; fields of one parent are not independent.

    Returns
    -------
    dict
        The logarithm of the shape ratio per frequency, the overlap of the two shapes (1 when they are
        equal) and the ratio of the variances, each with the 16-84% interval of the resampling.
    """
    if len(synthetic_rows) != len(synthetic_parents):
        raise ValueError("synthetic row and parent-id counts differ")
    if len(real_rows) != len(real_parents):
        raise ValueError("real row and parent-id counts differ")
    synthetic = _PowerSet(synthetic_rows, synthetic_parents, k)
    real = _PowerSet(real_rows, real_parents, k)
    best = _compare(synthetic.typical(), real.typical(), k)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        synthetic_draw = synthetic.typical(synthetic.clusters.resample(rng))
        draws.append(_compare(synthetic_draw, real.typical(real.clusters.resample(rng)), k))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratio_p16, ratio_p84 = np.nanpercentile(
            np.stack([draw.log_ratio for draw in draws]), [16, 84], axis=0)
    return {
        "k": k.tolist(),
        "log_shape_ratio": {
            "median": finite_list(best.log_ratio),
            "p16": finite_list(ratio_p16),
            "p84": finite_list(ratio_p84),
        },
        "overlap": _interval(best.overlap, [draw.overlap for draw in draws]),
        "variance_ratio": _interval(best.variance_ratio, [draw.variance_ratio for draw in draws]),
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "unit": "parent cluster",
            "synthetic_parents": len(synthetic.clusters),
            "real_parents": len(real.clusters),
        },
        "x_label": "angular frequency (cycles / arcsec)",
        "y_label": "log₁₀ synthetic / real normalized scale power",
    }


def _variance(power: np.ndarray, k: np.ndarray) -> float:
    """Integral of the 2-D variance density over log frequency; NaN with fewer than two valid bins."""
    density = k**2 * np.asarray(power, dtype=np.float64)
    valid = np.isfinite(density) & (density >= 0) & (k > 0)
    if np.count_nonzero(valid) < 2:
        return math.nan
    return float(np.trapezoid(density[valid], np.log(k[valid])))


def _unit_variance(power: np.ndarray, k: np.ndarray) -> np.ndarray:
    """The variance density over log frequency, scaled to an integral of 1; NaN where it is not valid."""
    density = k**2 * np.asarray(power, dtype=np.float64)
    valid = np.isfinite(density) & (density >= 0) & (k > 0)
    shape = np.full_like(density, np.nan)
    variance = _variance(power, k)
    if np.isfinite(variance) and variance > 0:
        shape[valid] = density[valid] / variance
    return shape


def _compare(synthetic: ScaleAllocation, real: ScaleAllocation, k: np.ndarray) -> _Comparison:
    valid = (
        np.isfinite(synthetic.shape) & np.isfinite(real.shape)
        & (synthetic.shape > 0) & (real.shape > 0)
    )
    log_ratio = np.full_like(k, np.nan)
    log_ratio[valid] = np.log10(synthetic.shape[valid] / real.shape[valid])
    overlap = variance_ratio = math.nan
    if np.count_nonzero(valid) >= 2:
        overlap = float(np.trapezoid(
            np.sqrt(synthetic.shape[valid] * real.shape[valid]), np.log(k[valid])))
    if np.isfinite(synthetic.variance) and np.isfinite(real.variance) and real.variance > 0:
        variance_ratio = synthetic.variance / real.variance
    return _Comparison(log_ratio, float(np.clip(overlap, 0.0, 1.0)), variance_ratio)


def _interval(best: float, draws: Sequence[float]) -> dict[str, float]:
    return {
        "median": best,
        "p16": float(np.nanpercentile(draws, 16)),
        "p84": float(np.nanpercentile(draws, 84)),
    }
