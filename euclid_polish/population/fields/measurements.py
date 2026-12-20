"""Pixel statistics of one set of fields, measured one field at a time."""

from __future__ import annotations

import numpy as np

from euclid_polish.population.fields.geometry import (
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


def _power_geometry(size: int = ANALYSIS_SIZE) -> tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftfreq(size, d=PIXEL_SCALE_ARCSEC)
    fx = np.fft.rfftfreq(size, d=PIXEL_SCALE_ARCSEC)
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    positive = radius[radius > 0]
    edges = np.geomspace(max(1.0 / (size * PIXEL_SCALE_ARCSEC), positive.min()),
                         positive.max(), 25)
    return radius, edges


def _radial_average(values: np.ndarray, radius: np.ndarray,
                    edges: np.ndarray) -> np.ndarray:
    flat_r = radius.reshape(-1)
    flat_v = np.asarray(values).reshape(-1)
    which = np.digitize(flat_r, edges) - 1
    out = np.full(len(edges) - 1, np.nan, dtype=np.float64)
    for index in range(len(out)):
        selected = flat_v[which == index]
        selected = selected[np.isfinite(selected)]
        if selected.size:
            out[index] = float(np.mean(selected))
    return out


class FieldMeasurements:
    def __init__(self) -> None:
        self.radius, self.k_edges = _power_geometry()
        self.samples: list[list[np.ndarray]] = [[] for _ in BANDS]
        self.power: list[list[np.ndarray]] = [[] for _ in BANDS]
        self.field_means: list[list[float]] = [[] for _ in BANDS]
        self.field_metrics: list[dict[str, list[float]]] = [
            {metric: [] for metric in FIELD_METRICS} for _ in BANDS
        ]
        self.band_correlations: dict[str, list[float]] = {
            f"{BANDS[left]}:{BANDS[right]}": []
            for left in range(len(BANDS))
            for right in range(left + 1, len(BANDS))
        }
        self.band_correlation_parents: dict[str, list[str]] = {
            pair: [] for pair in self.band_correlations
        }
        self.parent_ids: list[str] = []
        self.sample_ids: list[str] = []
        self.count = 0
        self.window = np.outer(np.hanning(ANALYSIS_SIZE),
                               np.hanning(ANALYSIS_SIZE)).astype(np.float32)

    def add(
        self,
        field: np.ndarray,
        *,
        parent_id: str | int | None = None,
        sample_id: str | int | None = None,
    ) -> None:
        data = normalized_field(field)
        default_id = f"field-{self.count:06d}"
        parent = default_id if parent_id is None else str(parent_id)
        sample = default_id if sample_id is None else str(sample_id)
        if not parent:
            raise ValueError("field parent_id cannot be empty")
        if not sample:
            raise ValueError("field sample_id cannot be empty")
        self.parent_ids.append(parent)
        self.sample_ids.append(sample)
        self.count += 1
        for band in range(len(BANDS)):
            plane = data[..., band]
            values = plane[np.isfinite(plane)]
            if not values.size:
                raise ValueError(f"field has no finite {BANDS[band]} pixels")
            sampled = plane[::8, ::8].reshape(-1)
            sampled = sampled[np.isfinite(sampled)]
            self.samples[band].append(sampled)
            median = float(np.median(values))
            mean = float(np.mean(values))
            metrics = {
                "mean": mean,
                "median": median,
                "std": float(np.std(values)),
                "robust_std": float(
                    1.4826 * np.median(np.abs(values - median))
                ),
                "p01": float(np.percentile(values, 1)),
                "p99": float(np.percentile(values, 99)),
                "zero_fraction": float(np.mean(values == 0)),
                "negative_fraction": float(np.mean(values < 0)),
            }
            for metric, value in metrics.items():
                self.field_metrics[band][metric].append(value)
            self.field_means[band].append(mean)
            filled = np.where(np.isfinite(plane), plane, median)
            centered = (filled - mean) * self.window
            fft = np.fft.rfft2(centered)
            self.power[band].append(
                _radial_average(np.abs(fft) ** 2, self.radius, self.k_edges)
            )
        sampled_bands = data[::4, ::4, :].reshape(-1, len(BANDS))
        for left in range(len(BANDS)):
            for right in range(left + 1, len(BANDS)):
                pair = sampled_bands[:, [left, right]]
                pair = pair[np.all(np.isfinite(pair), axis=1)]
                if pair.shape[0] < 3:
                    continue
                if np.std(pair[:, 0]) == 0 or np.std(pair[:, 1]) == 0:
                    continue
                value = float(np.corrcoef(pair[:, 0], pair[:, 1])[0, 1])
                if np.isfinite(value):
                    key = f"{BANDS[left]}:{BANDS[right]}"
                    self.band_correlations[key].append(value)
                    self.band_correlation_parents[key].append(parent)

    @property
    def independent_parent_count(self) -> int:
        return len(set(self.parent_ids))

    @property
    def parent_sample_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for parent_id in self.parent_ids:
            counts[parent_id] = counts.get(parent_id, 0) + 1
        return counts
