"""Pixel statistics of synthetic fields next to those of Euclid fields."""

from __future__ import annotations

from typing import Any

import numpy as np

from euclid_polish.population.fields.bootstrap import (
    SCALE_BOOTSTRAPS,
    grouped_curve_summary,
    grouped_scalar_interval,
)
from euclid_polish.population.fields.geometry import BANDS
from euclid_polish.population.fields.measurements import FIELD_METRICS, FieldMeasurements
from euclid_polish.population.fields.scale_similarity import scale_similarity

PIXEL_QUANTILES = (0.1, 1.0, 5.0, 16.0, 50.0, 84.0, 95.0, 99.0, 99.9)


def field_comparison(synthetic: FieldMeasurements,
                   real: FieldMeasurements) -> dict[str, Any]:
    centers_k = np.sqrt(synthetic.k_edges[:-1] * synthetic.k_edges[1:])
    histograms: dict[str, Any] = {}
    power: dict[str, Any] = {}
    similarity: dict[str, Any] = {}
    quantiles: dict[str, Any] = {}
    relations: dict[str, Any] = {
        "mean_std": {},
        "median_robust_std": {},
    }

    for band_index, band in enumerate(BANDS):
        samples_s = np.concatenate(synthetic.samples[band_index])
        samples_r = np.concatenate(real.samples[band_index])
        combined = np.concatenate((samples_s, samples_r))
        # Use the complete shared range.  The former 0.2–99.8 percentile
        # window made the bulk of each distribution easier to see, but hid
        # the bright and negative tails that this comparison is meant to
        # expose.
        lo, hi = np.min(combined), np.max(combined)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = -1.0, 1.0
        edges = np.linspace(float(lo), float(hi), 65)

        def histogram_fraction(
            samples: np.ndarray,
            histogram_edges: np.ndarray = edges,
        ) -> np.ndarray:
            counts, _ = np.histogram(samples, bins=histogram_edges)
            total = max(int(counts.sum()), 1)
            return counts / total

        histograms[band] = {
            "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
            "synthetic": histogram_fraction(samples_s).tolist(),
            "real": histogram_fraction(samples_r).tolist(),
            "zero_bin": (
                int(np.clip(
                    np.searchsorted(edges, 0.0, side="right") - 1,
                    0,
                    len(edges) - 2,
                ))
                if lo <= 0.0 <= hi else None
            ),
            "x_label": "pixel brightness (e⁻ / stack)",
            "y_label": "fraction of sampled pixels / bin",
            "range": [float(lo), float(hi)],
        }
        quantiles[band] = {
            "q": list(PIXEL_QUANTILES),
            "synthetic": np.percentile(
                samples_s, PIXEL_QUANTILES
            ).astype(float).tolist(),
            "real": np.percentile(
                samples_r, PIXEL_QUANTILES
            ).astype(float).tolist(),
            "x_label": "pixel percentile",
            "y_label": "pixel brightness (e⁻ / stack)",
        }

        power[band] = {
            "k": centers_k.tolist(),
            "synthetic": grouped_curve_summary(
                synthetic.power[band_index],
                synthetic.parent_ids,
                seed=2100 + band_index,
            ),
            "real": grouped_curve_summary(
                real.power[band_index],
                real.parent_ids,
                seed=2200 + band_index,
            ),
            "x_label": "angular frequency (cycles / arcsec)",
            "y_label": "mean-subtracted power (e⁻²)",
        }
        similarity[band] = scale_similarity(
            synthetic.power[band_index],
            real.power[band_index],
            centers_k,
            seed=1701 + band_index,
            synthetic_parents=synthetic.parent_ids,
            real_parents=real.parent_ids,
        )
        relations["mean_std"][band] = {
            "synthetic": {
                "x": synthetic.field_metrics[band_index]["mean"],
                "y": synthetic.field_metrics[band_index]["std"],
                "parent_ids": synthetic.parent_ids,
            },
            "real": {
                "x": real.field_metrics[band_index]["mean"],
                "y": real.field_metrics[band_index]["std"],
                "parent_ids": real.parent_ids,
            },
            "x_label": "field mean (e⁻ / pixel)",
            "y_label": "field standard deviation (e⁻ / pixel)",
        }
        relations["median_robust_std"][band] = {
            "synthetic": {
                "x": synthetic.field_metrics[band_index]["median"],
                "y": synthetic.field_metrics[band_index]["robust_std"],
                "parent_ids": synthetic.parent_ids,
            },
            "real": {
                "x": real.field_metrics[band_index]["median"],
                "y": real.field_metrics[band_index]["robust_std"],
                "parent_ids": real.parent_ids,
            },
            "x_label": "field median (e⁻ / pixel)",
            "y_label": "robust noise, 1.4826 × MAD (e⁻ / pixel)",
        }

    def field_summary(
        acc: FieldMeasurements,
        *,
        seed: int,
    ) -> dict[str, Any]:
        return {
            band: {
                metric: grouped_scalar_interval(
                    acc.field_metrics[index][metric],
                    acc.parent_ids,
                    seed=seed + 100 * index + metric_index,
                )
                for metric_index, metric in enumerate(FIELD_METRICS)
            }
            for index, band in enumerate(BANDS)
        }

    correlation_pairs = list(synthetic.band_correlations)
    synthetic_correlation_intervals = [
        grouped_scalar_interval(
            synthetic.band_correlations[pair],
            synthetic.band_correlation_parents[pair],
            seed=4100 + pair_index,
        )
        for pair_index, pair in enumerate(correlation_pairs)
    ]
    real_correlation_intervals = [
        grouped_scalar_interval(
            real.band_correlations[pair],
            real.band_correlation_parents[pair],
            seed=4200 + pair_index,
        )
        for pair_index, pair in enumerate(correlation_pairs)
    ]

    def correlation_payload(intervals: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            key: [interval[key] for interval in intervals]
            for key in ("median", "p16", "p84")
        } | {
            "median_ci": {
                key: [interval["median_ci"][key] for interval in intervals]
                for key in ("p16", "p84")
            },
        }

    band_correlation = {
        "pairs": [pair.replace("_E", "").replace(":", "–")
                  for pair in correlation_pairs],
        "synthetic": correlation_payload(synthetic_correlation_intervals),
        "real": correlation_payload(real_correlation_intervals),
        "interval": "field-to-field 16–84% range",
        "median_uncertainty": "16–84% parent-cluster bootstrap interval",
        "x_label": "band pair",
        "y_label": "within-field pixel correlation",
    }

    return {
        "bands": list(BANDS),
        "histograms": histograms,
        "quantiles": quantiles,
        "power": power,
        "scale_similarity": similarity,
        "relations": relations,
        "band_correlation": band_correlation,
        "summary": {
            "synthetic": field_summary(synthetic, seed=3100),
            "real": field_summary(real, seed=3200),
        },
        "sampling": {
            "field_distribution_unit": "256-pixel field",
            "uncertainty_unit": "parent cluster",
            "bootstrap_draws": SCALE_BOOTSTRAPS,
            "synthetic_independent_parents": (
                synthetic.independent_parent_count
            ),
            "real_independent_parents": real.independent_parent_count,
        },
    }
