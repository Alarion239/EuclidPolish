"""Summaries of the exposure differences over pointings."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from . import BANDS
from .numerics import amplitude_decision, clustered_interval


def exposure_summary(rows):
    summary = {}
    for band in BANDS:
        available = [
            r
            for r in rows
            if r["band"] == band and r["status"] == "measured" and r["stratum"] != "bright-star stress case"
        ]
        by_pointing = {}
        for row in available:
            by_pointing.setdefault(row["sample_id"], []).append(row)
        values = [float(np.mean([r["statistics"]["std_z"] for r in group])) for group in by_pointing.values()]
        ancestry = [
            sorted({e for r in group for e in r["input_exposure_ids"]}) for group in by_pointing.values()
        ]
        result = clustered_interval(values, ancestry)
        result["amplitude_target"] = amplitude_decision(result["ci95"])
        if band == "VIS":
            result["amplitude_target"] = "provisional: PSF grid coordinates unverified"
        result["pair_count"] = len(available)
        result["weighting"] = (
            "Average disjoint pairs within each pointing, then equal weight "
            "per pointing; cluster bootstrap by shared native exposure"
        )
        summary[band] = result
    return summary


def pointing_diagnostics(rows):
    """Descriptive associations on equally weighted pointings, never pixels."""
    records = []
    associations = {}
    for band in BANDS:
        groups = {}
        for row in rows:
            if (
                row["band"] == band
                and row["status"] == "measured"
                and row["stratum"] != "bright-star stress case"
            ):
                groups.setdefault(row["patch_id"], []).append(row)
        for patch_id, group in groups.items():
            brightness, correlations, apertures = [], [], []
            for row in group:
                stats = row["statistics"]
                strata = stats["brightness_strata"]
                if (
                    len(strata) >= 3
                    and min(strata[0]["count"], strata[2]["count"]) >= 10
                    and strata[0]["std_z"] > 0
                ):
                    brightness.append(strata[2]["std_z"] / strata[0]["std_z"])
                correlations.extend(
                    c["covariance_z"] / stats["std_z"] ** 2
                    for c in stats["spatial_covariance"]
                    if c["lag_yx"] in ([0, 1], [1, 0])
                    and c["pairs"] >= 64
                    and c["covariance_z"] is not None
                    and stats["std_z"] > 0
                )
                apertures.extend(
                    a["measured_sum_variance"] / a["mean_predicted_sum_variance"]
                    for a in stats["apertures"]
                    if a["square_side_pixels"] == 3
                    and a["count"] >= 8
                    and a["measured_sum_variance"] is not None
                    and a["mean_predicted_sum_variance"] > 0
                )
            records.append(
                {
                    "band": band,
                    "patch_id": patch_id,
                    "std_z": float(np.mean([r["statistics"]["std_z"] for r in group])),
                    "valid_fraction": float(np.mean([r["statistics"]["valid_fraction"] for r in group])),
                    "native_exposure_count": group[0]["native_exposure_count"],
                    "bright_to_faint_scatter": float(np.mean(brightness)) if brightness else None,
                    "lag_one_correlation": float(np.mean(correlations)) if correlations else None,
                    "aperture_variance_ratio_3px": float(np.mean(apertures)) if apertures else None,
                }
            )
        associations[band] = {}
        for metric in (
            "valid_fraction",
            "native_exposure_count",
            "bright_to_faint_scatter",
            "lag_one_correlation",
        ):
            pairs = [(r[metric], r["std_z"]) for r in records if r["band"] == band and r[metric] is not None]
            associations[band][metric] = {
                "pointings": len(pairs),
                "spearman_rho": float(spearmanr(*zip(*pairs, strict=True)).statistic)
                if len(pairs) >= 3 and len({x for x, _ in pairs}) > 1 and len({y for _, y in pairs}) > 1
                else None,
            }
    return {
        "pointings": records,
        "associations_with_std_z": associations,
        "interpretation": "Descriptive associations only, no causal attribution or significance claim; "
        "pair statistics averaged within each pointing.",
    }
