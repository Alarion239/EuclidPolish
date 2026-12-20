"""Medians and intervals that count each parent of the fields once."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

SCALE_BOOTSTRAPS = 256


def json_curve(values: np.ndarray) -> list[float | None]:
    return [float(value) if np.isfinite(value) else None
            for value in np.asarray(values).reshape(-1)]


def parent_groups(parent_ids: Sequence[str]) -> list[np.ndarray]:
    grouped: dict[str, list[int]] = {}
    for index, parent_id in enumerate(parent_ids):
        grouped.setdefault(str(parent_id), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in grouped.values()]


def cluster_bootstrap_indices(
    parent_ids: Sequence[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample parents while retaining every field within each selected parent."""
    groups = parent_groups(parent_ids)
    if not groups:
        raise ValueError("cannot bootstrap an empty parent collection")
    selected = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[index] for index in selected])


def grouped_curve_summary(
    rows: list[np.ndarray],
    parent_ids: Sequence[str],
    *,
    seed: int,
) -> dict[str, Any]:
    stacked = np.stack(rows)
    if len(stacked) != len(parent_ids):
        raise ValueError("row and parent-id counts differ")
    rng = np.random.default_rng(seed)
    boot = np.full((SCALE_BOOTSTRAPS, stacked.shape[1]), np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p16 = np.nanpercentile(stacked, 16, axis=0)
        median = np.nanmedian(stacked, axis=0)
        p84 = np.nanpercentile(stacked, 84, axis=0)
        for index in range(SCALE_BOOTSTRAPS):
            selected = cluster_bootstrap_indices(parent_ids, rng)
            boot[index] = np.nanmedian(stacked[selected], axis=0)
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
        "independent_parents": len(parent_groups(parent_ids)),
        "interval": "field-to-field 16–84% range",
        "median_uncertainty": "16–84% parent-cluster bootstrap interval",
    }


def grouped_scalar_interval(
    values: Sequence[float],
    parent_ids: Sequence[str],
    *,
    seed: int,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) != len(parent_ids):
        raise ValueError("value and parent-id counts differ")
    rng = np.random.default_rng(seed)
    boot = np.full(SCALE_BOOTSTRAPS, np.nan)
    for index in range(SCALE_BOOTSTRAPS):
        selected = cluster_bootstrap_indices(parent_ids, rng)
        boot[index] = float(np.nanmedian(array[selected]))
    return {
        "median": float(np.nanmedian(array)),
        "p16": float(np.nanpercentile(array, 16)),
        "p84": float(np.nanpercentile(array, 84)),
        "median_ci": {
            "p16": float(np.nanpercentile(boot, 16)),
            "p84": float(np.nanpercentile(boot, 84)),
        },
    }
