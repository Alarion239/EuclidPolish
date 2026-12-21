"""The stored Q1 sample of point sources that gives the stellar colors, and its Gaia comparison."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.instrument import AB_ZP_UJY
from euclid_polish.io.tolerant import finite
from euclid_polish_lab.population.survey.star_colors import (
    GAIA_TAP_PROVIDER,
    Q1_STELLAR_COLOR_FIELD_RADIUS_DEG,
    Q1_STELLAR_COLOR_SAMPLE_VERSION,
    stellar_color_fields,
)

#: A catalog row as ``csv.DictReader`` gives it.
Row = Mapping[str, Any]

COLOR_BANDS = ("vis", "y", "j", "h")
COLOR_SNR_FLOOR = 5.0
#: The least POINT_LIKE_PROB of a source that counts as a star.
POINT_LIKE_MIN = 0.9
#: Why a row can give no color, in the order of the checks.
_REJECTIONS: tuple[str, ...] = (
    "not_point_like", "no_phz_weight", "no_psf_magnitude", "incomplete_flux", "low_snr")
#: 2.5 / ln 10: magnitude error per unit fractional flux error.
_MAG_PER_FRACTIONAL_FLUX = 2.5 / math.log(10.0)


def magnitude_errors(flux: np.ndarray, flux_error: np.ndarray) -> np.ndarray:
    """Linearized AB magnitude errors 2.5/ln10 · σ_F / F."""
    return _MAG_PER_FRACTIONAL_FLUX * np.asarray(flux_error) / np.asarray(flux)


@dataclass(frozen=True)
class StarRows:
    """Catalog rows of one survey and the sky area they cover."""

    rows: list[dict[str, str]]
    area_arcmin2: float


@dataclass(frozen=True)
class StarColorSample:
    """Q1 point sources with usable colors, one array row per source.

    ``color`` has VIS-Y, Y-J and J-H; ``mag_sigma`` the magnitude errors in VIS, Y, J and H; ``fluxes`` the
    four aperture fluxes followed by their errors [µJy]; ``weight`` is PHZ_STAR_PROB.
    """

    magnitude: np.ndarray
    color: np.ndarray
    mag_sigma: np.ndarray
    weight: np.ndarray
    fluxes: np.ndarray
    #: Number of rows left out, per reason.
    rejected: dict[str, int]

    @property
    def count(self) -> int:
        return int(self.weight.size)


def read_rows(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_current_color_fields(meta: Mapping[str, Any]) -> None:
    """Raise a ``ValueError`` unless the Gaia rows were queried over the present fixed Q1 fields."""
    expected = stellar_color_fields()
    if (
        meta.get("sampling_kind") != "fixed_q1_magnitude_stratified_color_fields"
        or int(meta.get("version") or 0) != Q1_STELLAR_COLOR_SAMPLE_VERSION
        or int(meta.get("field_count") or 0) != len(expected)
        or meta.get("tap_provider") != GAIA_TAP_PROVIDER
        or meta.get("query_mode") != "sync"
        or meta.get("random_centres") is not False
        or not math.isclose(
            float(meta.get("radius_deg") or 0.0), Q1_STELLAR_COLOR_FIELD_RADIUS_DEG,
            rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError(
            "Stellar colour cache is stale; press Query MER + PHZ to refresh "
            "the fixed Q1 magnitude-stratified sample"
        )
    cached = meta.get("fields") or []
    if len(cached) != len(expected):
        raise ValueError("Fixed Q1 stellar-colour field provenance is incomplete")
    for (ra, dec, name), found in zip(expected, cached, strict=True):
        ra_delta = abs(ra - float(found["ra"]))
        if (
            min(ra_delta, 360.0 - ra_delta) > 1e-9
            or not math.isclose(dec, float(found["dec"]), rel_tol=0.0, abs_tol=1e-9)
            or str(found.get("name")) != name
        ):
            raise ValueError(
                "Stellar colour cache no longer matches the fixed Q1 fields; "
                "press Query MER + PHZ again"
            )


def flux_measurement(row: Row, band: str) -> tuple[float, float] | None:
    """Aperture flux and its error in one band [µJy]; ``None`` without a positive error."""
    flux = finite(row.get(f"flux_{band}_aper_uJy"))
    error = finite(row.get(f"fluxerr_{band}_aper_uJy"))
    if flux is None or error is None or error <= 0.0:
        return None
    return flux, error


def star_color_rows(rows: Iterable[Row]) -> StarColorSample:
    """Select the Q1 point sources whose colors calibrate the stellar colors.

    A row needs POINT_LIKE_PROB ≥ 0.9, a PHZ star probability (its weight), a
    VIS PSF magnitude (the binning variable, as for the counts) and aperture
    fluxes at S/N ≥ 5 in all four bands, so its magnitude errors are small
    enough to linearize. Stars in the color range are bright in NISP: the
    rows this cut removes (~20% at every magnitude) are almost all MER rows
    reporting absurd errors (tens to hundreds of µJy on a few-µJy-σ source).
    """
    rejected = dict.fromkeys(_REJECTIONS, 0)
    magnitude, weight, fluxes = [], [], []
    for row in rows:
        source = _color_source(row)
        if isinstance(source, str):
            rejected[source] += 1
            continue
        magnitude.append(source[0])
        weight.append(source[1])
        fluxes.append(source[2])
    measured = np.asarray(fluxes, dtype=np.float64).reshape(-1, 8)
    flux, error = measured[:, :4], measured[:, 4:]
    return StarColorSample(
        magnitude=np.asarray(magnitude, dtype=np.float64),
        color=np.asarray([_colors(values) for values in flux], dtype=np.float64).reshape(-1, 3),
        mag_sigma=np.asarray(
            [magnitude_errors(*pair) for pair in zip(flux, error, strict=True)],
            dtype=np.float64).reshape(-1, 4),
        weight=np.asarray(weight, dtype=np.float64),
        fluxes=measured,
        rejected=rejected,
    )


def _color_source(row: Row) -> tuple[float, float, np.ndarray] | str:
    """VIS PSF magnitude, star probability and fluxes of a usable row, or why the row is not used."""
    probability = finite(row.get("point_like_prob"))
    if probability is None or not POINT_LIKE_MIN <= probability <= 1.0:
        return "not_point_like"
    star_weight = finite(row.get("phz_star_prob"))
    if star_weight is None or not 0.0 < star_weight <= 1.0:
        return "no_phz_weight"
    psf_magnitude = finite(row.get("mag_vis_psf"))
    if psf_magnitude is None:
        return "no_psf_magnitude"
    measurements = [found for band in COLOR_BANDS if (found := flux_measurement(row, band)) is not None]
    if len(measurements) < len(COLOR_BANDS):
        return "incomplete_flux"
    flux, error = np.asarray(measurements).T
    if np.any(flux <= 0.0) or np.any(flux / error < COLOR_SNR_FLOOR):
        return "low_snr"
    return psf_magnitude, star_weight, np.concatenate((flux, error))


def _colors(flux: np.ndarray) -> np.ndarray:
    return -np.diff(AB_ZP_UJY - 2.5 * np.log10(flux))


def renoised_colors(colors: np.ndarray, fluxes: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Colors of a star at ``colors`` measured with one row's flux errors.

    The star keeps the row's VIS flux; the NISP fluxes follow from the
    colors, every band gets its own Gaussian flux error, and the colors are
    remeasured (None if a noised flux is not positive).
    """
    offsets = np.concatenate(([0.0], np.cumsum(colors)))
    true_flux = fluxes[0] * np.power(10.0, 0.4 * offsets)
    noised = true_flux + fluxes[4:] * rng.standard_normal(4)
    if np.any(noised <= 0.0):
        return None
    return -np.diff(-2.5 * np.log10(noised))
