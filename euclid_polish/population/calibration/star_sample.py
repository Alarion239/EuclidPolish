"""The stored Q1 sample of point sources that gives the stellar colors, and its Gaia comparison."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import finite
from euclid_polish.population.survey.star_colors import (
    Q1_STELLAR_COLOR_FIELD_RADIUS_DEG,
    Q1_STELLAR_COLOR_SAMPLE_VERSION,
    stellar_color_fields,
)
from euclid_polish.sky.generation.stellar_sed import magnitude_errors

AB_ZEROPOINT_UJY_MAG = 23.9
# Gaia (E)DR3 G-band AB and Vega zero points are 25.8010446445 and
# 25.6873668671 mag, respectively.  The archive's phot_g_mean_mag is Vega.
GAIA_G_AB_MINUS_VEGA_MAG = 25.8010446445 - 25.6873668671
_GAIA_TAP_PROVIDER = "ARI Gaia TAP"
COLOR_SNR_FLOOR = 5.0
COLOR_BANDS = ("vis", "y", "j", "h")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_current_color_fields(
    meta: dict[str, Any], euclid_rows: list[dict[str, str]],
) -> None:
    """Reject legacy random-centre caches and incomplete fixed-Q1 samples."""
    del euclid_rows
    if (
        meta.get("sampling_kind")
        != "fixed_q1_magnitude_stratified_color_fields"
        or int(meta.get("version") or 0) != Q1_STELLAR_COLOR_SAMPLE_VERSION
        or int(meta.get("field_count") or 0) != len(stellar_color_fields())
        or meta.get("tap_provider") != _GAIA_TAP_PROVIDER
        or meta.get("query_mode") != "sync"
        or meta.get("random_centres") is not False
        or not math.isclose(
            float(meta.get("radius_deg") or 0.0),
            Q1_STELLAR_COLOR_FIELD_RADIUS_DEG,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError(
            "Stellar colour cache is stale; press Query MER + PHZ to refresh "
            "the fixed Q1 magnitude-stratified sample"
        )
    expected = stellar_color_fields()
    cached = meta.get("fields") or []
    if len(cached) != len(expected):
        raise ValueError("Fixed Q1 stellar-colour field provenance is incomplete")
    for (wanted_ra, wanted_dec, wanted_name), found in zip(
        expected, cached, strict=True,
    ):
        ra_delta = abs(wanted_ra - float(found["ra"]))
        ra_delta = min(ra_delta, 360.0 - ra_delta)
        if ra_delta > 1e-9 or not math.isclose(
            wanted_dec, float(found["dec"]),
            rel_tol=0.0, abs_tol=1e-9,
        ) or str(found.get("name")) != wanted_name:
            raise ValueError(
                "Stellar colour cache no longer matches the fixed Q1 fields; "
                "press Query MER + PHZ again"
            )


def flux_measurement(row: dict[str, str], band: str) -> tuple[float, float] | None:
    flux = finite(row.get(f"flux_{band}_aper_uJy"))
    error = finite(row.get(f"fluxerr_{band}_aper_uJy"))
    if flux is None or error is None or error <= 0.0:
        return None
    return float(flux), float(error)


def star_color_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Select the Q1 point sources whose colours calibrate the stellar colours.

    A row needs POINT_LIKE_PROB ≥ 0.9, a PHZ star probability (its weight), a
    VIS PSF magnitude (the binning variable, as for the counts) and aperture
    fluxes at S/N ≥ 5 in all four bands, so its magnitude errors are small
    enough to linearise. Stars in the colour range are bright in NISP: the
    rows this cut removes (~20% at every magnitude) are almost all MER rows
    reporting absurd errors (tens to hundreds of µJy on a few-µJy-σ source).
    """
    magnitude: list[float] = []
    color: list[list[float]] = []
    mag_sigma: list[np.ndarray] = []
    weight: list[float] = []
    fluxes: list[list[float]] = []
    rejected = {
        "not_point_like": 0, "no_phz_weight": 0, "no_psf_magnitude": 0,
        "incomplete_flux": 0, "low_snr": 0,
    }
    for row in rows:
        probability = finite(row.get("point_like_prob"))
        if probability is None or not 0.9 <= probability <= 1.0:
            rejected["not_point_like"] += 1
            continue
        star_weight = finite(row.get("phz_star_prob"))
        if star_weight is None or not 0.0 < star_weight <= 1.0:
            rejected["no_phz_weight"] += 1
            continue
        psf_magnitude = finite(row.get("mag_vis_psf"))
        if psf_magnitude is None:
            rejected["no_psf_magnitude"] += 1
            continue
        measurements = [flux_measurement(row, band) for band in COLOR_BANDS]
        if any(item is None for item in measurements):
            rejected["incomplete_flux"] += 1
            continue
        flux = np.asarray([item[0] for item in measurements if item is not None])
        error = np.asarray([item[1] for item in measurements if item is not None])
        if np.any(flux <= 0.0) or np.any(flux / error < COLOR_SNR_FLOOR):
            rejected["low_snr"] += 1
            continue
        band_magnitude = AB_ZEROPOINT_UJY_MAG - 2.5 * np.log10(flux)
        magnitude.append(psf_magnitude)
        color.append(list(-np.diff(band_magnitude)))
        mag_sigma.append(magnitude_errors(flux, error))
        weight.append(star_weight)
        fluxes.append([*flux, *error])
    return {
        "magnitude": np.asarray(magnitude, dtype=np.float64),
        "color": np.asarray(color, dtype=np.float64).reshape(-1, 3),
        "mag_sigma": np.asarray(mag_sigma, dtype=np.float64).reshape(-1, 4),
        "weight": np.asarray(weight, dtype=np.float64),
        # VIS/Y/J/H aperture fluxes then errors [µJy], for the re-noising check.
        "fluxes": np.asarray(fluxes, dtype=np.float64).reshape(-1, 8),
        "rejected": rejected,
    }


def renoised_colors(
    colors: np.ndarray, fluxes: np.ndarray, rng: np.random.Generator,
) -> np.ndarray | None:
    """Colours of a star at ``colors`` measured with one row's flux errors.

    The star keeps the row's VIS flux; the NISP fluxes follow from the
    colours, every band gets its own Gaussian flux error, and the colours are
    remeasured (None if a noised flux is not positive).
    """
    vis_flux = fluxes[0]
    offsets = np.concatenate(([0.0], np.cumsum(colors)))
    true_flux = vis_flux * np.power(10.0, 0.4 * offsets)
    noised = true_flux + fluxes[4:] * rng.standard_normal(4)
    if np.any(noised <= 0.0):
        return None
    return -np.diff(-2.5 * np.log10(noised))
