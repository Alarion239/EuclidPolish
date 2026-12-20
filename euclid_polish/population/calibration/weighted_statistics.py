"""Weighted summaries and histograms of measured stars."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

#: The colors of a :class:`WeightedColors`, in the order of its columns.
COLOR_NAMES = ("vis_y", "y_j", "j_h")


def weighted_moments(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Mean, standard deviation and the 16%, 50% and 84% quantiles; the weights must have a positive sum."""
    total = float(np.sum(weights))
    mean = float(np.sum(values * weights) / total)
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) - 0.5 * weights[order]
    return {
        "mean": mean,
        "std": float(np.sqrt(np.sum(weights * (values - mean) ** 2) / total)),
        **{
            name: float(np.interp(quantile * total, cumulative, values[order]))
            for name, quantile in (("p16", 0.16), ("p50", 0.50), ("p84", 0.84))
        },
    }


def effective_count(weights: np.ndarray) -> float:
    """Number of equally weighted objects with the same relative error of their sum."""
    total = float(np.sum(weights))
    return float(total * total / np.sum(weights ** 2))


@dataclass(frozen=True)
class WeightedColors:
    """Colors of weighted stars, one row per star and one column per color of :data:`COLOR_NAMES`."""

    colors: np.ndarray
    weights: np.ndarray

    def summary(self) -> dict[str, Any]:
        """Number of stars and, when there are any, the moments of each color."""
        if not self.weights.size:
            return {"count": 0, "effective_weight": 0.0}
        return {
            "count": int(self.weights.size),
            "effective_weight": float(np.sum(self.weights)),
            "effective_n": effective_count(self.weights),
            **{
                name: weighted_moments(self.colors[:, index], self.weights)
                for index, name in enumerate(COLOR_NAMES)
            },
        }

    def probability_density(self, color: str, edges: np.ndarray) -> list[float]:
        """Weighted histogram of one color, as a share of all stars per magnitude."""
        if not self.weights.size:
            return [0.0] * (edges.size - 1)
        counts, _ = np.histogram(
            self.colors[:, COLOR_NAMES.index(color)], bins=edges, weights=self.weights)
        return (counts / float(np.sum(self.weights)) / np.diff(edges)).tolist()
