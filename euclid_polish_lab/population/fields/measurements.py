"""Pixel statistics of one set of fields, measured one field at a time."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np

from euclid_polish_lab.population.fields.geometry import (
    ANALYSIS_SIZE,
    BANDS,
    PIXEL_SCALE_ARCSEC,
    normalized_field,
)

FIELD_METRICS = (
    "mean",
    "median",
    "std",
    "robust_std",
    "p01",
    "p99",
    "zero_fraction",
    "negative_fraction",
)
_FREQUENCY_BINS = 24


class FieldMeasurements:
    """Statistics of every field added so far; the pixels themselves are not kept.

    Attributes
    ----------
    k_edges : numpy.ndarray
        Edges of the angular-frequency bins of the power spectra, in cycles per arcsecond.
    samples, power : list of list of numpy.ndarray
        Per band, one entry per field: every eighth pixel in both directions, and the power spectrum.
    field_metrics : list of dict
        Per band, the values of each of ``FIELD_METRICS``, one per field.
    band_correlations, band_correlation_parents : dict
        Per pair of bands, the pixel correlation inside each field where it is defined, and its parent.
    parent_ids : list of str
        The parent of each field.
    """

    def __init__(self) -> None:
        self._radius, self.k_edges = _power_geometry()
        self._window = np.outer(np.hanning(ANALYSIS_SIZE), np.hanning(ANALYSIS_SIZE)).astype(np.float32)
        self.samples: list[list[np.ndarray]] = [[] for _ in BANDS]
        self.power: list[list[np.ndarray]] = [[] for _ in BANDS]
        self.field_metrics: list[dict[str, list[float]]] = [
            {metric: [] for metric in FIELD_METRICS} for _ in BANDS
        ]
        pairs = [f"{left}:{right}" for left, right in combinations(BANDS, 2)]
        self.band_correlations: dict[str, list[float]] = {pair: [] for pair in pairs}
        self.band_correlation_parents: dict[str, list[str]] = {pair: [] for pair in pairs}
        self.parent_ids: list[str] = []

    @property
    def count(self) -> int:
        """Number of fields."""
        return len(self.parent_ids)

    @property
    def independent_parent_count(self) -> int:
        """Number of different parents."""
        return len(set(self.parent_ids))

    @property
    def parent_sample_counts(self) -> dict[str, int]:
        """Number of fields of each parent."""
        return dict(Counter(self.parent_ids))

    def add(self, field: np.ndarray, *, parent_id: str | int | None = None) -> None:
        """Measure one field; without ``parent_id`` it is its own parent."""
        data = normalized_field(field)
        parent = f"field-{self.count:06d}" if parent_id is None else str(parent_id)
        if not parent:
            raise ValueError("field parent_id cannot be empty")
        for index, band in enumerate(BANDS):
            self._add_band(index, band, data[..., index])
        self._add_correlations(data, parent)
        self.parent_ids.append(parent)

    def _add_band(self, index: int, band: str, plane: np.ndarray) -> None:
        values = plane[np.isfinite(plane)]
        if not values.size:
            raise ValueError(f"field has no finite {band} pixels")
        sampled = plane[::8, ::8].reshape(-1)
        self.samples[index].append(sampled[np.isfinite(sampled)])
        metrics = _field_metrics(values)
        for metric, value in metrics.items():
            self.field_metrics[index][metric].append(value)
        filled = np.where(np.isfinite(plane), plane, metrics["median"])
        spectrum = np.fft.rfft2((filled - metrics["mean"]) * self._window)
        self.power[index].append(_radial_average(np.abs(spectrum) ** 2, self._radius, self.k_edges))

    def _add_correlations(self, data: np.ndarray, parent: str) -> None:
        sampled = data[::4, ::4, :].reshape(-1, len(BANDS))
        for left, right in combinations(range(len(BANDS)), 2):
            pair = sampled[:, [left, right]]
            pair = pair[np.all(np.isfinite(pair), axis=1)]
            if pair.shape[0] < 3 or np.std(pair[:, 0]) == 0 or np.std(pair[:, 1]) == 0:
                continue
            value = float(np.corrcoef(pair[:, 0], pair[:, 1])[0, 1])
            if np.isfinite(value):
                key = f"{BANDS[left]}:{BANDS[right]}"
                self.band_correlations[key].append(value)
                self.band_correlation_parents[key].append(parent)


def _field_metrics(values: np.ndarray) -> dict[str, float]:
    median = float(np.median(values))
    return {
        "mean": float(np.mean(values)),
        "median": median,
        "std": float(np.std(values)),
        "robust_std": float(1.4826 * np.median(np.abs(values - median))),
        "p01": float(np.percentile(values, 1)),
        "p99": float(np.percentile(values, 99)),
        "zero_fraction": float(np.mean(values == 0)),
        "negative_fraction": float(np.mean(values < 0)),
    }


def _power_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Angular frequency of each pixel of the transform, and the edges of the logarithmic bins."""
    fy = np.fft.fftfreq(ANALYSIS_SIZE, d=PIXEL_SCALE_ARCSEC)
    fx = np.fft.rfftfreq(ANALYSIS_SIZE, d=PIXEL_SCALE_ARCSEC)
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    positive = radius[radius > 0]
    lowest = max(1.0 / (ANALYSIS_SIZE * PIXEL_SCALE_ARCSEC), positive.min())
    return radius, np.geomspace(lowest, positive.max(), _FREQUENCY_BINS + 1)


def _radial_average(values: np.ndarray, radius: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of the finite values in each frequency bin; NaN in an empty bin."""
    flat = np.asarray(values).reshape(-1)
    which = np.digitize(radius.reshape(-1), edges) - 1
    average = np.full(len(edges) - 1, np.nan, dtype=np.float64)
    for index in range(len(average)):
        selected = flat[which == index]
        selected = selected[np.isfinite(selected)]
        if selected.size:
            average[index] = float(np.mean(selected))
    return average
