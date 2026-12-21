"""Summaries over pointings of the MER comparison and of the exposure differences."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from . import BANDS
from .numerics import amplitude_decision, clustered_interval

#: What the report correlates with the scatter of the normalized differences.
ASSOCIATED_METRICS = (
    "valid_fraction",
    "native_exposure_count",
    "bright_to_faint_scatter",
    "lag_one_correlation",
)


def _central_pairs(rows: list[dict[str, Any]], band: str) -> list[dict[str, Any]]:
    """The measured pairs of a band, without the bright-star stress case."""
    return [
        r
        for r in rows
        if r["band"] == band and r["status"] == "measured" and r["stratum"] != "bright-star stress case"
    ]


def exposure_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean std(Z) of each band over pointings, with its interval and the verdict on the 5% target."""
    summary: dict[str, Any] = {}
    for band in BANDS:
        available = _central_pairs(rows, band)
        by_pointing: dict[int, list[dict[str, Any]]] = {}
        for row in available:
            by_pointing.setdefault(row["sample_id"], []).append(row)
        values = [float(np.mean([r["statistics"]["std_z"] for r in group])) for group in by_pointing.values()]
        ancestry = [
            sorted({e for r in group for e in r["input_exposure_ids"]}) for group in by_pointing.values()
        ]
        result = clustered_interval(values, ancestry)
        summary[band] = {
            **result,
            "amplitude_target": amplitude_decision(result["ci95"])
            if band != "VIS"
            else "provisional: PSF grid coordinates unverified",
            "pair_count": len(available),
            "weighting": "Average disjoint pairs within each pointing, then equal weight "
            "per pointing; cluster bootstrap by shared native exposure",
        }
    return summary


def _spearman(first: list[float], second: list[float]) -> float:
    return float(spearmanr(first, second).statistic)


def _bright_to_faint_scatter(statistics: dict[str, Any]) -> list[float]:
    """Scatter between the 90th and 99th brightness percentile over the scatter below the median."""
    strata = statistics["brightness_strata"]
    if (
        len(strata) >= 3
        and min(strata[0]["count"], strata[2]["count"]) >= 10
        and strata[0]["std_z"] > 0
    ):
        return [strata[2]["std_z"] / strata[0]["std_z"]]
    return []


def _lag_one_correlations(statistics: dict[str, Any]) -> list[float]:
    return [
        c["covariance_z"] / statistics["std_z"] ** 2
        for c in statistics["spatial_covariance"]
        if c["lag_yx"] in ([0, 1], [1, 0])
        and c["pairs"] >= 64
        and c["covariance_z"] is not None
        and statistics["std_z"] > 0
    ]


def _aperture_variance_ratios(statistics: dict[str, Any]) -> list[float]:
    """Measured over predicted variance of sums in 3-pixel squares."""
    return [
        a["measured_sum_variance"] / a["mean_predicted_sum_variance"]
        for a in statistics["apertures"]
        if a["square_side_pixels"] == 3
        and a["count"] >= 8
        and a["measured_sum_variance"] is not None
        and a["mean_predicted_sum_variance"] > 0
    ]


def _pointing_record(band: str, patch_id: str, group: list[dict[str, Any]]) -> dict[str, Any]:
    """Means over the exposure pairs of one pointing."""
    statistics = [row["statistics"] for row in group]

    def mean(values_of: Callable[[dict[str, Any]], list[float]]) -> float | None:
        values = [value for stats in statistics for value in values_of(stats)]
        return float(np.mean(values)) if values else None

    return {
        "band": band,
        "patch_id": patch_id,
        "std_z": float(np.mean([stats["std_z"] for stats in statistics])),
        "valid_fraction": float(np.mean([stats["valid_fraction"] for stats in statistics])),
        "native_exposure_count": group[0]["native_exposure_count"],
        "bright_to_faint_scatter": mean(_bright_to_faint_scatter),
        "lag_one_correlation": mean(_lag_one_correlations),
        "aperture_variance_ratio_3px": mean(_aperture_variance_ratios),
    }


def _association_with_std_z(records: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    known = [r for r in records if r[metric] is not None]
    values, std_z = [r[metric] for r in known], [r["std_z"] for r in known]
    varied = len(known) >= 3 and len(set(values)) > 1 and len(set(std_z)) > 1
    return {"pointings": len(known), "spearman_rho": _spearman(values, std_z) if varied else None}


def pointing_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive associations on equally weighted pointings, never pixels."""
    records: list[dict[str, Any]] = []
    associations: dict[str, Any] = {}
    for band in BANDS:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in _central_pairs(rows, band):
            groups.setdefault(row["patch_id"], []).append(row)
        in_band = [_pointing_record(band, patch_id, group) for patch_id, group in groups.items()]
        records += in_band
        associations[band] = {
            metric: _association_with_std_z(in_band, metric) for metric in ASSOCIATED_METRICS
        }
    return {
        "pointings": records,
        "associations_with_std_z": associations,
        "interpretation": "Descriptive associations only, no causal attribution or significance claim; "
        "pair statistics averaged within each pointing.",
    }


def mer_associations(mer: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank correlation of the MAD/total-RMS ratio with properties of the central patches."""
    associations: dict[str, Any] = {}
    for band in BANDS:
        central = [
            r for r in mer if r["band"] == band and r["kind"] == "central" and r["status"] == "measured"
        ]
        ratio = [r["mad_to_total_rms_ratio"] for r in central]
        associations[band] = {}
        for key in ("science_p99_native", "legacy_mask_fraction", "official_rms_median", "flagged_fraction"):
            values = [r[key] for r in central]
            associations[band][key] = _spearman(values, ratio) if len(set(values)) > 1 else None
    return {
        "spearman_rho": associations,
        "meaning": "Associations with MAD/total-RMS ratio across central pointings; "
        "no independence/significance claim",
    }


def stress_rms_range(root: Path, mer: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """How much of the bright-star patch sits at the largest official RMS."""
    ranges = []
    for row in mer:
        if row["kind"] != "extreme" or row["status"] != "measured":
            continue
        with np.load(root / row["arrays"]) as a:
            rms, flags = a["official_rms"], a["flags"]
        maximum = float(np.nanmax(rms))
        at_max = rms == maximum
        ranges.append(
            {
                "band": row["band"],
                "median": row["official_rms_median"],
                "maximum": maximum,
                "fraction_at_maximum": float(at_max.mean()),
                "fraction_at_maximum_with_invalid_bit_clear": float(np.mean(((flags & 1) == 0)[at_max])),
            }
        )
    return ranges


def is_complete(
    manifest: dict[str, Any], mer: list[dict[str, Any]], differences: list[dict[str, Any]]
) -> bool:
    """All 192 patch-bands measured, the four examples reproduced, and the 40 selected cases audited."""
    examples = [r["saved_example"]["passed"] for r in mer if "saved_example" in r]
    audited = {(r["patch_id"], r["band"]) for r in differences}
    expected = {(s["patch_id"], b) for s in manifest.get("validation_selection", []) for b in BANDS}
    measured_bands = {r["band"] for r in differences if r["status"] == "measured"}
    return (
        sum(r["status"] == "measured" for r in mer) == 192
        and len(examples) == 4
        and all(examples)
        and len(expected) == 40
        and expected <= audited
        and measured_bands >= set(BANDS)
    )
