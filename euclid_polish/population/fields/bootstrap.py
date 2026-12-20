"""Medians and their intervals when fields that share a parent are not independent."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

BOOTSTRAP_DRAWS = 256


class ParentClusters:
    """The fields of each parent; a resampling draws parents and keeps all fields of each."""

    def __init__(self, parent_ids: Sequence[str]) -> None:
        if not parent_ids:
            raise ValueError("cannot bootstrap an empty parent collection")
        grouped: dict[str, list[int]] = {}
        for index, parent_id in enumerate(parent_ids):
            grouped.setdefault(str(parent_id), []).append(index)
        self.fields = len(parent_ids)
        self._groups = [np.asarray(indices, dtype=np.int64) for indices in grouped.values()]

    def __len__(self) -> int:
        return len(self._groups)

    def resample(self, rng: np.random.Generator) -> np.ndarray:
        """Indices of the fields of as many parents as there are, drawn with replacement."""
        selected = rng.integers(0, len(self._groups), len(self._groups))
        return np.concatenate([self._groups[index] for index in selected])


def json_curve(values: np.ndarray) -> list[float | None]:
    """The values as a list that JSON can hold: ``None`` where they are not finite."""
    return [float(value) if np.isfinite(value) else None for value in np.asarray(values).reshape(-1)]


def grouped_curve_summary(rows: Sequence[np.ndarray], parent_ids: Sequence[str],
                          *, seed: int) -> dict[str, Any]:
    """Median and 16-84% range of one curve per field, and the interval of the median over the parents."""
    stacked = np.stack(rows)
    clusters = ParentClusters(parent_ids)
    if len(stacked) != clusters.fields:
        raise ValueError("row and parent-id counts differ")
    rng = np.random.default_rng(seed)
    boot = np.full((BOOTSTRAP_DRAWS, stacked.shape[1]), np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p16 = np.nanpercentile(stacked, 16, axis=0)
        median = np.nanmedian(stacked, axis=0)
        p84 = np.nanpercentile(stacked, 84, axis=0)
        for index in range(BOOTSTRAP_DRAWS):
            boot[index] = np.nanmedian(stacked[clusters.resample(rng)], axis=0)
        median_p16 = np.nanpercentile(boot, 16, axis=0)
        median_p84 = np.nanpercentile(boot, 84, axis=0)
    return {
        "p16": json_curve(p16),
        "median": json_curve(median),
        "p84": json_curve(p84),
        "median_ci": {
            "p16": json_curve(median_p16),
            "p84": json_curve(median_p84),
        },
        "independent_parents": len(clusters),
        "interval": "field-to-field 16–84% range",
        "median_uncertainty": "16–84% parent-cluster bootstrap interval",
    }


def grouped_scalar_interval(values: Sequence[float], parent_ids: Sequence[str],
                            *, seed: int) -> dict[str, Any]:
    """Median and 16-84% range of one number per field, and the interval of the median over the parents."""
    array = np.asarray(values, dtype=np.float64)
    clusters = ParentClusters(parent_ids)
    if len(array) != clusters.fields:
        raise ValueError("value and parent-id counts differ")
    rng = np.random.default_rng(seed)
    boot = np.full(BOOTSTRAP_DRAWS, np.nan)
    for index in range(BOOTSTRAP_DRAWS):
        boot[index] = float(np.nanmedian(array[clusters.resample(rng)]))
    return {
        "median": float(np.nanmedian(array)),
        "p16": float(np.nanpercentile(array, 16)),
        "p84": float(np.nanpercentile(array, 84)),
        "median_ci": {
            "p16": float(np.nanpercentile(boot, 16)),
            "p84": float(np.nanpercentile(boot, 84)),
        },
    }
