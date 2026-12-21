"""Fit of the stellar population: Q1 counts and the colors of Q1 point sources."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish_lab.population.archive import write_artifact
from euclid_polish_lab.population.calibration.artifacts import star_candidate_path
from euclid_polish_lab.population.calibration.star_color_model import build_star_color_model
from euclid_polish_lab.population.calibration.star_counts_fit import GaiaCounts, fit_star_magnitude_law
from euclid_polish_lab.population.calibration.star_fit_report import StarFit, fit_report
from euclid_polish_lab.population.calibration.star_sample import (
    COLOR_BANDS,
    COLOR_SNR_FLOOR,
    StarRows,
    read_rows,
    require_current_color_fields,
    star_color_rows,
)
from euclid_polish_lab.population.calibration.weighted_statistics import effective_count, weighted_moments
from euclid_polish_lab.population.survey.star_colors import (
    Q1_STELLAR_COLOR_SAMPLE_VERSION,
    q1_gaia_color_catalog_path,
    q1_gaia_color_meta_path,
    q1_stellar_color_catalog_path,
    q1_stellar_color_meta_path,
)
from euclid_polish_lab.population.survey.star_counts import read_q1_phz_star_counts

_STAR_POPULATION_VERSION = 7
#: The law is Euclid alone; Gaia G counts are only overlaid for comparison.
_STAR_FIT_VERSION = "q1-phz-straight-counts-euclid-colors-v6"
_MIN_COLOR_ROWS = 200
_FLUX_FIELDS = [f"flux_{band}_aper_uJy" for band in COLOR_BANDS]
_ERROR_FIELDS = [f"fluxerr_{band}_aper_uJy" for band in COLOR_BANDS]
_GAIA_SAMPLING_KEYS = (
    "version", "sampling_kind", "field_count", "radius_deg", "area_deg2", "fields", "random_centres",
)


@dataclass(frozen=True)
class _StarSurvey:
    """The stored queries that the stellar fit reads."""

    euclid_rows: list[dict[str, str]]
    gaia_rows: list[dict[str, str]]
    euclid_meta: dict[str, Any]
    gaia_meta: dict[str, Any]
    q1_counts: dict[str, Any]

    @classmethod
    def read(cls) -> _StarSurvey:
        euclid_rows = _read_flux_rows()
        gaia_rows = read_rows(q1_gaia_color_catalog_path())
        gaia_meta = json.loads(q1_gaia_color_meta_path().read_text())
        euclid_meta = json.loads(q1_stellar_color_meta_path().read_text())
        require_current_color_fields(gaia_meta)
        if int(euclid_meta.get("version") or 0) != Q1_STELLAR_COLOR_SAMPLE_VERSION:
            raise ValueError(
                "Stellar colour cache is stale; press Query MER + PHZ to refresh "
                "the Euclid-only colour sample"
            )
        counts = read_q1_phz_star_counts(
            bright=float(Config.STAR_MAG_BRIGHT), faint=float(Config.STAR_MAG_FAINT))
        return cls(euclid_rows, gaia_rows, euclid_meta, gaia_meta, counts)

    @property
    def digest(self) -> str:
        return _digest({
            "euclid": self.euclid_rows,
            "gaia": self.gaia_rows,
            "q1_phz_star_counts": self.q1_counts,
        }, default=str)


def fit_star_population() -> dict[str, Any]:
    """Fit the stellar population to the stored Q1 queries and write it as the candidate.

    The counts weighted with PHZ_STAR_PROB give the magnitudes, and the point sources of the fixed Q1 fields
    give the colors. Gaia is a comparison only.

    Returns
    -------
    dict
        The candidate as written to :func:`star_candidate_path`. It is not ``valid`` when its colors, measured
        again with the Q1 errors, do not reproduce the measured ones.
    """
    survey = _StarSurvey.read()
    gaia = GaiaCounts.of(
        StarRows(survey.gaia_rows, float(survey.gaia_meta["area_arcmin2"])),
        bright=float(Config.STAR_MAG_BRIGHT), faint=float(Config.STAR_MAG_FAINT))
    law, count_diagnostics = fit_star_magnitude_law(gaia, survey.q1_counts)
    colors = star_color_rows(survey.euclid_rows)
    if colors.count < _MIN_COLOR_ROWS:
        raise ValueError(
            f"only {colors.count} Q1 point sources are usable for stellar colours; "
            f"at least {_MIN_COLOR_ROWS} are required"
        )
    fit = StarFit(
        magnitude_law=law,
        count_diagnostics=count_diagnostics,
        colors=colors,
        color_model=build_star_color_model(
            colors.magnitude, colors.color, colors.mag_sigma, colors.weight,
            mag_bright=law.mag_bright, mag_faint=law.mag_faint),
        q1_counts=survey.q1_counts,
        gaia=gaia,
    )
    population = _population(law, count_diagnostics, survey.q1_counts)
    report = fit_report(fit, population)
    payload = {
        "version": _STAR_POPULATION_VERSION,
        "kind": "star_population_fit",
        "valid": report["quality_gates"]["passed"],
        "warnings": [],
        **_coverage(survey, fit),
        "population": population,
        "color_model": fit.color_model,
        "fingerprint_inputs": _fingerprint_inputs(survey, law),
        **report,
    }
    payload["fingerprint"] = _digest(payload)
    write_artifact(star_candidate_path(), payload)
    return payload


def _read_flux_rows() -> list[dict[str, str]]:
    """The Q1 color sample; a ``ValueError`` unless it carries the fluxes and their errors."""
    try:
        rows = read_rows(q1_stellar_color_catalog_path())
    except (OSError, csv.Error) as exc:
        raise ValueError(
            "cannot read the raw Euclid flux catalog required for stellar fitting"
        ) from exc
    if not rows or not {*_FLUX_FIELDS, *_ERROR_FIELDS} <= rows[0].keys():
        raise ValueError(
            "stellar fitting requires flux_y_aper_uJy/fluxerr_y_aper_uJy "
            "and the corresponding VIS/J/H fields"
        )
    return rows


def _population(
    law: StraightMagnitudeLaw, diagnostics: dict[str, Any], q1_counts: dict[str, Any],
) -> dict[str, Any]:
    """The magnitudes of the stars: the law that is sampled and the counts it was fitted to."""
    edges = np.asarray(q1_counts["edges"], dtype=np.float64)
    counts = np.asarray([float(item["expected_stars"]) for item in q1_counts["bins"]], dtype=np.float64)
    variance = float(sum(float(item["classification_variance"]) for item in q1_counts["bins"]))
    return {
        "density_arcmin2": law.integrated_density(),
        "magnitude_slope": law.slope,
        "mag_bright": law.mag_bright,
        "mag_faint": law.mag_faint,
        "magnitude_distribution": {
            **law.to_payload(),
            "expected_count_per_bin": counts.tolist(),
            "phz_expected_count": float(np.sum(counts)),
            "classification_variance": variance,
            "count_cache_source": "Q1 PHZ_STAR_PROB",
            "fit_diagnostics": diagnostics,
        },
        "weighted_statistics": weighted_summary(
            0.5 * (edges[:-1] + edges[1:]), counts,
            area_arcmin2=float(q1_counts["footprint_area_arcmin2"]),
            classification_variance=variance),
    }


def weighted_summary(
    values: np.ndarray, weights: np.ndarray, *, area_arcmin2: float, classification_variance: float,
) -> dict[str, float]:
    """Moments of weighted objects, with their expected number and its error from the classification."""
    populated = weights > 0.0
    values, weights = values[populated], weights[populated]
    total = float(np.sum(weights))
    if total <= 0.0:
        raise ValueError("Q1 PHZ stellar counts have zero total probability weight")
    sigma = float(np.sqrt(max(classification_variance, 0.0)))
    return {
        "expected_count": total,
        "density_arcmin2": total / area_arcmin2,
        **weighted_moments(values, weights),
        "effective_n": effective_count(weights),
        "classification_sigma_count": sigma,
        "classification_sigma_density_arcmin2": sigma / area_arcmin2,
    }


def _coverage(survey: _StarSurvey, fit: StarFit) -> dict[str, Any]:
    """What the fit was made from, how many rows it used and how they were selected."""
    counts, meta, model = survey.q1_counts, survey.euclid_meta, fit.color_model
    populated_bins = int(np.sum(np.asarray(model["bin_weight"]) >= model["min_bin_weight"]))
    return {
        "coverage_notes": [
            (
                f"normalized VIS counts with PHZ_STAR_PROB over "
                f"{float(counts['footprint_area_deg2']):g} deg² of Q1"
            ),
            (
                f"colours from {fit.colors.count:,} Q1 point sources (no Gaia match); "
                f"{populated_bins} of {len(model['bin_source'])} 0.5-mag "
                "bins sampled on their own, the rest use the nearest one"
            ),
        ],
        "coverage": {
            "euclid_rows": len(survey.euclid_rows),
            "color_rows": fit.colors.count,
            "color_weight": float(np.sum(fit.colors.weight)),
            "rejected_rows": fit.colors.rejected,
            "count_check_gaia_rows": len(survey.gaia_rows),
        },
        "color_sample_provenance": {
            "version": int(meta["version"]),
            "field_count": int(meta["field_count"]),
            "radius_deg": float(meta["radius_deg"]),
            "area_arcmin2": float(meta["area_arcmin2"]),
            **{
                key: meta.get(key)
                for key in (
                    "sampling_kind", "fields", "random_centres", "rows_per_bracket_limit", "selection")
            },
            "role": "Euclid point-source colours only",
        },
        "population_provenance": {
            "area_deg2": float(counts["footprint_area_deg2"]),
            "area_arcmin2": float(counts["footprint_area_arcmin2"]),
            **{
                key: counts[key]
                for key in ("survey", "fields", "magnitude_field", "classification_field", "selection")
            },
        },
        "classification_weighting": {
            "population_selection": "POINT_LIKE_PROB >= 0.9 over Q1",
            "population_star_weight": "PHZ_STAR_PROB over selected Q1 rows",
            "color_star_weight": "PHZ_STAR_PROB in the fixed Q1 colour sample",
        },
        "fit": {
            "color_rows": fit.colors.count,
            "populated_bins": populated_bins,
            "selection": {
                "point_like_prob_min": 0.9,
                "color_band_snr_min": COLOR_SNR_FLOOR,
                "binning_magnitude": "VIS PSF",
                "flux_fields": _FLUX_FIELDS,
            },
        },
    }


def _fingerprint_inputs(survey: _StarSurvey, law: StraightMagnitudeLaw) -> dict[str, Any]:
    return {
        "euclid_catalog_version": Q1_STELLAR_COLOR_SAMPLE_VERSION,
        "euclid_rows": len(survey.euclid_rows),
        "gaia_rows": len(survey.gaia_rows),
        "q1_area_arcmin2": float(survey.q1_counts["footprint_area_arcmin2"]),
        "q1_phz_star_counts": survey.q1_counts,
        "gaia_sampling": {key: survey.gaia_meta.get(key) for key in _GAIA_SAMPLING_KEYS},
        "fit_version": _STAR_FIT_VERSION,
        "selection": {
            "bright_limit": law.mag_bright,
            "faint_limit": law.mag_faint,
            "population_selection": "POINT_LIKE_PROB >= 0.9",
            "population_probability_field": "PHZ_STAR_PROB",
            "color_probability_field": "PHZ_STAR_PROB",
            "flux_fields": _FLUX_FIELDS,
            "error_fields": _ERROR_FIELDS,
        },
        "catalog_digest": survey.digest,
    }


def _digest(value: Any, *, default: Any = None) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=default, separators=(",", ":")).encode()).hexdigest()
