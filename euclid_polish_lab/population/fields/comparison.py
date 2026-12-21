"""Pixel statistics of synthetic fields next to those of Euclid fields."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from euclid_polish_lab.population.fields.bootstrap import (
    BOOTSTRAP_DRAWS,
    grouped_curve_summary,
    grouped_scalar_interval,
)
from euclid_polish_lab.population.fields.geometry import BANDS
from euclid_polish_lab.population.fields.measurements import FIELD_METRICS, FieldMeasurements
from euclid_polish_lab.population.fields.scale_similarity import scale_similarity

PIXEL_QUANTILES = (0.1, 1.0, 5.0, 16.0, 50.0, 84.0, 95.0, 99.0, 99.9)
_HISTOGRAM_BINS = 64


def field_comparison(synthetic: FieldMeasurements, real: FieldMeasurements) -> dict[str, Any]:
    """Every statistic of the two sets of fields that the comparison page draws, per band.

    The intervals resample the parents of the fields, because the Euclid fields of one parent overlap in
    sky conditions and are not independent.
    """
    frequencies = np.sqrt(synthetic.k_edges[:-1] * synthetic.k_edges[1:])
    samples = {
        band: (np.concatenate(synthetic.samples[index]), np.concatenate(real.samples[index]))
        for index, band in enumerate(BANDS)
    }
    return {
        "bands": list(BANDS),
        "histograms": {band: _histogram(*samples[band]) for band in BANDS},
        "quantiles": {band: _quantiles(*samples[band]) for band in BANDS},
        "power": {
            band: _power(synthetic, real, index, frequencies) for index, band in enumerate(BANDS)
        },
        "scale_similarity": {
            band: scale_similarity(
                synthetic.power[index], real.power[index], frequencies,
                seed=1701 + index,
                synthetic_parents=synthetic.parent_ids, real_parents=real.parent_ids,
            )
            for index, band in enumerate(BANDS)
        },
        "relations": {
            "mean_std": {
                band: _relation(synthetic, real, index, "mean", "std") | {
                    "x_label": "field mean (e⁻ / pixel)",
                    "y_label": "field standard deviation (e⁻ / pixel)",
                }
                for index, band in enumerate(BANDS)
            },
            "median_robust_std": {
                band: _relation(synthetic, real, index, "median", "robust_std") | {
                    "x_label": "field median (e⁻ / pixel)",
                    "y_label": "robust noise, 1.4826 × MAD (e⁻ / pixel)",
                }
                for index, band in enumerate(BANDS)
            },
        },
        "band_correlation": _band_correlation(synthetic, real),
        "summary": {
            "synthetic": _metric_intervals(synthetic, seed=3100),
            "real": _metric_intervals(real, seed=3200),
        },
        "sampling": {
            "field_distribution_unit": "256-pixel field",
            "uncertainty_unit": "parent cluster",
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "synthetic_independent_parents": synthetic.independent_parent_count,
            "real_independent_parents": real.independent_parent_count,
        },
    }


def _histogram(synthetic: np.ndarray, real: np.ndarray) -> dict[str, Any]:
    """Shares of the pixels per bin over the whole shared range, the bright and negative tails included."""
    combined = np.concatenate((synthetic, real))
    low, high = np.min(combined), np.max(combined)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = -1.0, 1.0
    edges = np.linspace(float(low), float(high), _HISTOGRAM_BINS + 1)

    def shares(samples: np.ndarray) -> list[float]:
        counts, _ = np.histogram(samples, bins=edges)
        return (counts / max(int(counts.sum()), 1)).tolist()

    zero_bin = int(np.clip(np.searchsorted(edges, 0.0, side="right") - 1, 0, _HISTOGRAM_BINS - 1))
    return {
        "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "synthetic": shares(synthetic),
        "real": shares(real),
        "zero_bin": zero_bin if low <= 0.0 <= high else None,
        "x_label": "pixel brightness (e⁻ / stack)",
        "y_label": "fraction of sampled pixels / bin",
        "range": [float(low), float(high)],
    }


def _quantiles(synthetic: np.ndarray, real: np.ndarray) -> dict[str, Any]:
    return {
        "q": list(PIXEL_QUANTILES),
        "synthetic": np.percentile(synthetic, PIXEL_QUANTILES).astype(float).tolist(),
        "real": np.percentile(real, PIXEL_QUANTILES).astype(float).tolist(),
        "x_label": "pixel percentile",
        "y_label": "pixel brightness (e⁻ / stack)",
    }


def _power(synthetic: FieldMeasurements, real: FieldMeasurements, band: int,
           frequencies: np.ndarray) -> dict[str, Any]:
    return {
        "k": frequencies.tolist(),
        "synthetic": grouped_curve_summary(synthetic.power[band], synthetic.parent_ids, seed=2100 + band),
        "real": grouped_curve_summary(real.power[band], real.parent_ids, seed=2200 + band),
        "x_label": "angular frequency (cycles / arcsec)",
        "y_label": "mean-subtracted power (e⁻²)",
    }


def _relation(synthetic: FieldMeasurements, real: FieldMeasurements, band: int,
              x: str, y: str) -> dict[str, Any]:
    """Two metrics of each field, as the points of a scatter plot."""
    return {
        name: {
            "x": fields.field_metrics[band][x],
            "y": fields.field_metrics[band][y],
            "parent_ids": fields.parent_ids,
        }
        for name, fields in (("synthetic", synthetic), ("real", real))
    }


def _metric_intervals(fields: FieldMeasurements, *, seed: int) -> dict[str, Any]:
    return {
        band: {
            metric: grouped_scalar_interval(
                fields.field_metrics[index][metric], fields.parent_ids,
                seed=seed + 100 * index + metric_index,
            )
            for metric_index, metric in enumerate(FIELD_METRICS)
        }
        for index, band in enumerate(BANDS)
    }


def _band_correlation(synthetic: FieldMeasurements, real: FieldMeasurements) -> dict[str, Any]:
    pairs = list(synthetic.band_correlations)
    return {
        "pairs": [pair.replace("_E", "").replace(":", "–") for pair in pairs],
        "synthetic": _correlation_intervals(synthetic, pairs, seed=4100),
        "real": _correlation_intervals(real, pairs, seed=4200),
        "interval": "field-to-field 16–84% range",
        "median_uncertainty": "16–84% parent-cluster bootstrap interval",
        "x_label": "band pair",
        "y_label": "within-field pixel correlation",
    }


def _correlation_intervals(fields: FieldMeasurements, pairs: Sequence[str], *, seed: int) -> dict[str, Any]:
    intervals = [
        grouped_scalar_interval(
            fields.band_correlations[pair], fields.band_correlation_parents[pair], seed=seed + index)
        for index, pair in enumerate(pairs)
    ]
    return {
        key: [interval[key] for interval in intervals] for key in ("median", "p16", "p84")
    } | {
        "median_ci": {
            key: [interval["median_ci"][key] for interval in intervals] for key in ("p16", "p84")
        },
    }
