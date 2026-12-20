"""Fit of the stellar population: Q1 counts and the colors of Q1 point sources."""

from __future__ import annotations

import csv
import hashlib
import json
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.tolerant import finite
from euclid_polish.population.archive import write_artifact
from euclid_polish.population.calibration.artifacts import star_candidate_path
from euclid_polish.population.calibration.star_counts_fit import (
    GAIA_BIN_WIDTH_MAG,
    fit_star_magnitude_law,
    fixed_width_edges,
)
from euclid_polish.population.calibration.star_sample import (
    COLOR_BANDS,
    COLOR_SNR_FLOOR,
    GAIA_G_AB_MINUS_VEGA_MAG,
    read_rows,
    renoised_colors,
    require_current_color_fields,
    star_color_rows,
)
from euclid_polish.population.survey.star_colors import (
    Q1_STELLAR_COLOR_SAMPLE_VERSION,
    q1_gaia_color_catalog_path,
    q1_gaia_color_meta_path,
    q1_stellar_color_catalog_path,
    q1_stellar_color_meta_path,
)
from euclid_polish.population.survey.star_counts import read_q1_phz_star_counts
from euclid_polish.sky.generation.stellar_sed import (
    EmpiricalStellarPrior,
    StarColorModel,
    build_star_color_model,
    deconvolved_draw,
)

_STAR_POPULATION_VERSION = 7
#: The law is Euclid alone; Gaia G counts are only overlaid for comparison.
_STAR_FIT_VERSION = "q1-phz-straight-counts-euclid-colors-v6"
_COLOR_ORDER = ("vis_y", "y_j", "j_h")


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float,
) -> float | None:
    if values.size == 0 or weights.size != values.size:
        return None
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = np.maximum(weights[order], 0.0)
    total = float(np.sum(sorted_weights))
    if total <= 0.0:
        return None
    cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
    return float(np.interp(float(quantile) * total, cumulative, sorted_values))


def weighted_summary(
    values: np.ndarray, weights: np.ndarray, *, area_arcmin2: float,
    classification_variance: float = 0.0,
) -> dict[str, Any]:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    values, weights = values[valid], weights[valid]
    total = float(np.sum(weights))
    mean = float(np.sum(values * weights) / total) if total > 0.0 else None
    std = (
        float(np.sqrt(np.sum(weights * (values - mean) ** 2) / total))
        if total > 0.0 and mean is not None else None
    )
    sum_sq = float(np.sum(weights ** 2))
    return {
        "expected_count": total,
        "density_arcmin2": total / area_arcmin2 if area_arcmin2 > 0 else None,
        "mean": mean,
        "std": std,
        "p16": _weighted_quantile(values, weights, 0.16),
        "p50": _weighted_quantile(values, weights, 0.50),
        "p84": _weighted_quantile(values, weights, 0.84),
        "effective_n": total * total / sum_sq if sum_sq > 0.0 else 0.0,
        "classification_sigma_count": float(np.sqrt(max(classification_variance, 0.0))),
        "classification_sigma_density_arcmin2": (
            float(np.sqrt(max(classification_variance, 0.0)) / area_arcmin2)
            if area_arcmin2 > 0 else None
        ),
    }


def _weighted_histogram(
    values: np.ndarray, weights: np.ndarray, *, bins: np.ndarray,
    area_arcmin2: float,
) -> dict[str, Any]:
    counts, edges = np.histogram(values, bins=bins, weights=weights)
    widths = np.diff(edges)
    return {
        "x": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "observed": (counts / area_arcmin2 / widths).tolist(),
        "observed_count": int(values.size),
        "weighted_count": float(np.sum(weights)),
    }


def _weighted_color_summary(
    colors: np.ndarray, weights: np.ndarray,
) -> dict[str, Any]:
    if colors.size == 0 or weights.size != colors.shape[0]:
        return {"count": 0, "effective_weight": 0.0}
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    total = float(np.sum(weights))
    output: dict[str, Any] = {
        "count": int(colors.shape[0]),
        "effective_weight": total,
        "effective_n": float(total * total / max(np.sum(weights ** 2), 1e-20)),
    }
    for index, name in enumerate(_COLOR_ORDER):
        values = colors[:, index]
        order = np.argsort(values)
        sorted_values = values[order]
        sorted_weights = weights[order]
        cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
        mean = float(np.sum(values * weights) / max(total, 1e-20))
        output[name] = {
            "mean": mean,
            "std": float(np.sqrt(np.sum(weights * (values - mean) ** 2) / max(total, 1e-20))),
            "p16": float(np.interp(0.16 * total, cumulative, sorted_values)),
            "p50": float(np.interp(0.50 * total, cumulative, sorted_values)),
            "p84": float(np.interp(0.84 * total, cumulative, sorted_values)),
        }
    return output


def _fit_star_population_euclid() -> dict[str, Any]:
    """Fit PHZ number counts plus Euclid-only point-source colours."""
    faint = float(Config.STAR_MAG_FAINT)
    bright = float(Config.STAR_MAG_BRIGHT)
    gaia_rows = read_rows(q1_gaia_color_catalog_path())
    euclid_rows = read_rows(q1_stellar_color_catalog_path())
    meta = json.loads(q1_gaia_color_meta_path().read_text())
    euclid_meta = json.loads(q1_stellar_color_meta_path().read_text())
    require_current_color_fields(meta, euclid_rows)
    if int(euclid_meta.get("version") or 0) != Q1_STELLAR_COLOR_SAMPLE_VERSION:
        raise ValueError(
            "Stellar colour cache is stale; press Query MER + PHZ to refresh "
            "the Euclid-only colour sample"
        )
    q1_counts = read_q1_phz_star_counts(bright=bright, faint=faint)
    magnitude_law, magnitude_fit_diagnostics = (
        fit_star_magnitude_law(gaia_rows, meta, q1_counts)
    )

    selected = star_color_rows(euclid_rows)
    row_count = int(selected["weight"].size)
    if row_count < 200:
        raise ValueError(
            f"only {row_count} Q1 point sources are usable for stellar colours; "
            "at least 200 are required"
        )
    color_model = build_star_color_model(
        selected["magnitude"], selected["color"], selected["mag_sigma"],
        selected["weight"], mag_bright=bright, mag_faint=faint,
    )
    sampler = StarColorModel.from_payload(color_model)

    # Per observed row: its raw colours, one posterior draw of its true
    # colours (the same deconvolution generation uses) and that draw measured
    # again with the row's own flux errors, which must reproduce the raw
    # distribution.
    diagnostic_rng = np.random.default_rng(71591)
    latent_colors: list[np.ndarray] = []
    predictive_colors: list[np.ndarray] = []
    predictive_weights: list[float] = []
    for index in range(row_count):
        location, intrinsic = sampler.bin_moments[
            sampler.serving_bin(float(selected["magnitude"][index]))
        ]
        latent = deconvolved_draw(
            location, intrinsic, selected["color"][index],
            sampler.noise_covariance[index], diagnostic_rng,
        )
        latent_colors.append(latent)
        predictive = renoised_colors(
            latent, selected["fluxes"][index], diagnostic_rng,
        )
        if predictive is not None:
            predictive_colors.append(predictive)
            predictive_weights.append(float(selected["weight"][index]))
    latent_weights = list(selected["weight"])
    dirty_colors = list(selected["color"])
    dirty_weights = list(selected["weight"])

    magnitude_bins = np.asarray(q1_counts["edges"], dtype=np.float64)
    counts = np.asarray([
        float(item["expected_stars"]) for item in q1_counts["bins"]
    ], dtype=np.float64)
    classification_variance = float(sum(
        float(item["classification_variance"]) for item in q1_counts["bins"]
    ))
    area = float(q1_counts["footprint_area_arcmin2"])
    total_count = float(np.sum(counts))
    if total_count <= 0.0:
        raise ValueError("Q1 PHZ stellar counts have zero total probability weight")
    populated_bins = int(np.sum(
        np.asarray(color_model["bin_weight"]) >= color_model["min_bin_weight"]
    ))
    payload: dict[str, Any] = {
        "version": _STAR_POPULATION_VERSION,
        "kind": "star_population_fit",
        "valid": True,
        "warnings": [],
        "coverage_notes": [
            (
                f"normalized VIS counts with PHZ_STAR_PROB over "
                f"{float(q1_counts['footprint_area_deg2']):g} deg² of Q1"
            ),
            (
                f"colours from {row_count:,} Q1 point sources (no Gaia match); "
                f"{populated_bins} of {len(color_model['bin_source'])} 0.5-mag "
                "bins sampled on their own, the rest use the nearest one"
            ),
        ],
        "coverage": {
            "euclid_rows": len(euclid_rows),
            "color_rows": row_count,
            "color_weight": float(np.sum(selected["weight"])),
            "rejected_rows": selected["rejected"],
            "count_check_gaia_rows": len(gaia_rows),
        },
        "color_sample_provenance": {
            "version": int(euclid_meta["version"]),
            "field_count": int(euclid_meta["field_count"]),
            "radius_deg": float(euclid_meta["radius_deg"]),
            "area_arcmin2": float(euclid_meta["area_arcmin2"]),
            "sampling_kind": euclid_meta.get("sampling_kind"),
            "fields": euclid_meta.get("fields"),
            "random_centres": euclid_meta.get("random_centres"),
            "rows_per_bracket_limit": euclid_meta.get("rows_per_bracket_limit"),
            "selection": euclid_meta.get("selection"),
            "role": "Euclid point-source colours only",
        },
        "population_provenance": {
            "survey": q1_counts["survey"],
            "fields": q1_counts["fields"],
            "area_deg2": float(q1_counts["footprint_area_deg2"]),
            "area_arcmin2": area,
            "magnitude_field": q1_counts["magnitude_field"],
            "classification_field": q1_counts["classification_field"],
            "selection": q1_counts["selection"],
        },
        "population": {
            "density_arcmin2": magnitude_law.integrated_density(),
            "magnitude_slope": magnitude_law.slope,
            "mag_bright": bright,
            "mag_faint": faint,
            "magnitude_distribution": {
                **magnitude_law.to_payload(),
                "expected_count_per_bin": counts.tolist(),
                "phz_expected_count": total_count,
                "classification_variance": classification_variance,
                "count_cache_source": "Q1 PHZ_STAR_PROB",
                "fit_diagnostics": magnitude_fit_diagnostics,
            },
            "weighted_statistics": weighted_summary(
                0.5 * (magnitude_bins[:-1] + magnitude_bins[1:]),
                counts,
                area_arcmin2=area,
                classification_variance=classification_variance,
            ),
        },
        "classification_weighting": {
            "population_selection": "POINT_LIKE_PROB >= 0.9 over Q1",
            "population_star_weight": "PHZ_STAR_PROB over selected Q1 rows",
            "color_star_weight": "PHZ_STAR_PROB in the fixed Q1 colour sample",
        },
        "color_model": color_model,
        "fit": {
            "color_rows": row_count,
            "populated_bins": populated_bins,
            "selection": {
                "point_like_prob_min": 0.9,
                "color_band_snr_min": COLOR_SNR_FLOOR,
                "binning_magnitude": "VIS PSF",
                "flux_fields": [
                    f"flux_{band}_aper_uJy" for band in COLOR_BANDS
                ],
            },
        },
        "fingerprint_inputs": {
            "euclid_catalog_version": Q1_STELLAR_COLOR_SAMPLE_VERSION,
            "euclid_rows": len(euclid_rows),
            "gaia_rows": len(gaia_rows),
            "q1_area_arcmin2": area,
            "q1_phz_star_counts": q1_counts,
            "gaia_sampling": {
                key: meta.get(key)
                for key in (
                    "version", "sampling_kind", "field_count", "radius_deg",
                    "area_deg2", "fields", "random_centres",
                )
            },
            "fit_version": _STAR_FIT_VERSION,
            "selection": {
                "bright_limit": bright,
                "faint_limit": faint,
                "population_selection": "POINT_LIKE_PROB >= 0.9",
                "population_probability_field": "PHZ_STAR_PROB",
                "color_probability_field": "PHZ_STAR_PROB",
                "flux_fields": [
                    f"flux_{band}_aper_uJy" for band in COLOR_BANDS
                ],
                "error_fields": [
                    f"fluxerr_{band}_aper_uJy" for band in COLOR_BANDS
                ],
            },
        },
    }
    model = EmpiricalStellarPrior.from_payload(payload)
    rng = np.random.default_rng(71033)
    fitted = [
        model.sample(rng, model.sample_magnitude(rng))
        for _ in range(10_000)
    ]
    fitted_colors = np.asarray([
        [
            sed.magnitudes["VIS"] - sed.magnitudes["Y_E"],
            sed.magnitudes["Y_E"] - sed.magnitudes["J_E"],
            sed.magnitudes["J_E"] - sed.magnitudes["H_E"],
        ] for sed in fitted
    ])
    magnitude_centres = 0.5 * (magnitude_bins[:-1] + magnitude_bins[1:])
    fitted_vis_density = magnitude_law.density(magnitude_centres)
    gaia_g_ab = np.asarray([
        float(value) + GAIA_G_AB_MINUS_VEGA_MAG
        for row in gaia_rows
        if str(row.get("central_selected_star") or "0").strip() != "1"
        and (value := finite(row.get("g_mag"))) is not None
    ], dtype=np.float64)
    gaia_fit = magnitude_fit_diagnostics["gaia"]
    gaia_bin_width = GAIA_BIN_WIDTH_MAG
    gaia_edges = fixed_width_edges(bright, faint, gaia_bin_width)
    gaia_centres = 0.5 * (gaia_edges[:-1] + gaia_edges[1:])
    gaia_counts, _ = np.histogram(gaia_g_ab, bins=gaia_edges)
    gaia_density = (
        gaia_counts.astype(np.float64)
        / float(meta["area_arcmin2"])
        / np.diff(gaia_edges)
    )
    gaia_fitted_density = (
        np.power(
            10.0,
            float(gaia_fit["slope"]) * gaia_centres + float(gaia_fit["intercept"]),
        ).tolist()
        if gaia_fit is not None else None
    )
    latent_array = np.asarray(latent_colors)
    latent_weight_array = np.asarray(latent_weights)
    dirty_array = np.asarray(dirty_colors)
    dirty_weight_array = np.asarray(dirty_weights)
    predictive_array = np.asarray(predictive_colors)
    predictive_weight_array = np.asarray(predictive_weights)
    diagnostics: dict[str, Any] = {
        "stellar_density_by_magnitude": {
            "x": magnitude_centres.tolist(),
            "observed": (
                counts / area / np.diff(magnitude_bins)
            ).tolist(),
            "fitted": fitted_vis_density.tolist(),
            "gaia_x": gaia_centres.tolist(),
            "gaia_observed": gaia_density.tolist(),
            "gaia_fitted": gaia_fitted_density,
            "fit_ranges": {
                "q1": [
                    float(magnitude_fit_diagnostics["q1"]["fit_bright"]),
                    float(magnitude_fit_diagnostics["q1"]["fit_faint"]),
                ],
                "gaia": (
                    [float(gaia_fit["fit_bright"]), float(gaia_fit["fit_faint"])]
                    if gaia_fit is not None else None
                ),
            },
            "sampling_interval": [bright, faint],
            "label": "Q1 PHZ probability-weighted stellar density",
            "unit": "stars / arcmin² / mag",
            "x_label": "native survey magnitude [AB]",
        },
        "parameters": {},
    }
    for index, key in enumerate(_COLOR_ORDER):
        observed_latent = latent_array[:, index] if latent_array.size else np.asarray([])
        dirty = dirty_array[:, index] if dirty_array.size else np.asarray([])
        fitted_values = fitted_colors[:, index]
        bins = np.linspace(
            min(float(np.percentile(fitted_values, 1)), float(np.percentile(observed_latent, 1)))
            if observed_latent.size else float(np.percentile(fitted_values, 1)),
            max(float(np.percentile(fitted_values, 99)), float(np.percentile(observed_latent, 99)))
            if observed_latent.size else float(np.percentile(fitted_values, 99)),
            25,
        )
        intrinsic_hist = _weighted_histogram(
            observed_latent, latent_weight_array, bins=bins,
            area_arcmin2=float(np.sum(latent_weight_array)),
        ) if observed_latent.size else {"x": (0.5 * (bins[:-1] + bins[1:])).tolist(), "observed": [0.0] * 24}
        dirty_hist = _weighted_histogram(
            dirty, dirty_weight_array, bins=bins,
            area_arcmin2=float(np.sum(dirty_weight_array)),
        ) if dirty.size else {"observed": [0.0] * 24}
        predictive_hist = _weighted_histogram(
            predictive_array[:, index], predictive_weight_array, bins=bins,
            area_arcmin2=float(np.sum(predictive_weight_array)),
        ) if predictive_array.size else {"observed": [0.0] * 24}
        fitted_hist, _ = np.histogram(fitted_values, bins=bins)
        widths = np.diff(bins)
        latent_summary = _weighted_color_summary(
            latent_array, latent_weight_array,
        )
        dirty_summary = _weighted_color_summary(dirty_array, dirty_weight_array)
        latent_stats = dict(latent_summary.get(key, {}))
        latent_stats.update({
            "expected_count": latent_summary.get("effective_weight"),
            "effective_n": latent_summary.get("effective_n"),
        })
        dirty_stats = dict(dirty_summary.get(key, {}))
        dirty_stats.update({
            "expected_count": dirty_summary.get("effective_weight"),
            "effective_n": dirty_summary.get("effective_n"),
        })
        parameters = {
            **intrinsic_hist,
            "fitted": (fitted_hist / max(len(fitted_values), 1) / widths).tolist(),
            "fitted_count": len(fitted_values),
            "label": key.replace("_", " "),
            "unit": "AB mag",
            "density_unit": "probability density",
            "observed_label": "Estimated true colours of observed stars",
            "dirty_observed": dirty_hist.get("observed", [0.0] * 24),
            "dirty_observed_label": "Raw Euclid catalogue colours",
            "posterior_predictive": predictive_hist.get("observed", [0.0] * 24),
            "posterior_predictive_label": (
                "Estimated colours with simulated Euclid noise"
            ),
            "statistics": latent_stats,
            "dirty_statistics": dirty_stats,
            "posterior_predictive_statistics": _weighted_color_summary(
                predictive_array, predictive_weight_array,
            ),
            "summary": latent_summary,
            "dirty_summary": dirty_summary,
            "x": (0.5 * (bins[:-1] + bins[1:])).tolist(),
        }
        diagnostics["parameters"][key] = parameters
    payload["diagnostics"] = diagnostics
    latent_summary = _weighted_color_summary(latent_array, latent_weight_array)
    predictive_summary = _weighted_color_summary(
        predictive_array, predictive_weight_array,
    )
    measured_summary = _weighted_color_summary(dirty_array, dirty_weight_array)
    quality_colors: dict[str, Any] = {}
    quality_pass = True
    for key in _COLOR_ORDER:
        latent_stats = latent_summary.get(key, {})
        measured_stats = measured_summary.get(key, {})
        predictive_stats = predictive_summary.get(key, {})
        median_error = abs(
            float(predictive_stats.get("p50", 0.0))
            - float(measured_stats.get("p50", 0.0))
        ) if measured_stats and predictive_stats else float("inf")
        measured_width = float(measured_stats.get("p84", 0.0)) - float(measured_stats.get("p16", 0.0))
        predictive_width = float(predictive_stats.get("p84", 0.0)) - float(predictive_stats.get("p16", 0.0))
        width_ratio = predictive_width / measured_width if measured_width > 0 else float("inf")
        quality_colors[key] = {
            "posterior_predictive_median_error_mag": median_error,
            "posterior_predictive_width_ratio": width_ratio,
            "intrinsic_summary": latent_stats,
            "measured_summary": measured_stats,
            "posterior_predictive_summary": predictive_stats,
        }
        quality_pass &= median_error <= 0.08 and 0.80 <= width_ratio <= 1.25
    payload["posterior_predictive"] = {
        "colors": quality_colors,
        "low_snr_rows_rejected": int(selected["rejected"]["low_snr"]),
    }
    payload["quality_gates"] = {
        "global_median_error_max_mag": 0.08,
        "robust_width_ratio_range": [0.80, 1.25],
        "passed": bool(quality_pass),
    }
    payload["valid"] = bool(payload["valid"] and quality_pass)
    payload["fingerprint_inputs"]["catalog_digest"] = hashlib.sha256(
        json.dumps({
            "euclid": euclid_rows,
            "gaia": gaia_rows,
            "q1_phz_star_counts": q1_counts,
        }, sort_keys=True, default=str, separators=(",", ":")).encode()
    ).hexdigest()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["fingerprint"] = hashlib.sha256(canonical.encode()).hexdigest()
    # Only the candidate is written here: the plot caches are written by
    # star_distribution_payload(persist=True), the fit job's next step, which
    # adds the generated stars and split keys every cached view carries.
    write_artifact(star_candidate_path(), payload)
    return payload


def fit_star_population(
    *, faint_limit: float | None = None, bright_limit: float | None = None,
) -> dict[str, Any]:
    """Fit the required flux-aware empirical stellar prior.

    The legacy exponential/blackbody fit was deleted (2acd91f) and there is
    no fallback: a population artifact must be tied to raw Euclid fluxes and
    errors so generation cannot silently change statistical models.
    """
    if faint_limit is not None or bright_limit is not None:
        raise ValueError(
            "custom stellar magnitude limits are not supported by the strict "
            "data-driven fit; refit the empirical catalog artifact"
        )
    try:
        rows = read_rows(q1_stellar_color_catalog_path())
        raw_keys = tuple(
            key
            for band in ("vis", "y", "j", "h")
            for key in (f"flux_{band}_aper_uJy", f"fluxerr_{band}_aper_uJy")
        )
        has_raw_flux = bool(rows) and all(
            all(key in row for key in raw_keys)
            for row in rows[: min(32, len(rows))]
        )
    except (OSError, csv.Error) as exc:
        raise ValueError(
            "cannot read the raw Euclid flux catalog required for stellar fitting"
        ) from exc
    if not has_raw_flux:
        raise ValueError(
            "stellar fitting requires flux_y_aper_uJy/fluxerr_y_aper_uJy "
            "and the corresponding VIS/J/H fields"
        )
    return _fit_star_population_euclid()
