"""Select the Euclid Q1 catalog rows that train the conditional color+SFR forest.

Row selection deliberately keeps the faint end. MER NISP photometry is forced
at the VIS position, so negative NISP aperture fluxes are unbiased noisy
measurements and are KEPT — filtering them would truncation-bias the faint
color distribution. Only a non-positive VIS flux (the detection band) drops a
row. Colors live in NISP/VIS flux-ratio space with per-row noise variances
propagated from the catalog flux errors; the sampler deconvolves them at
draw time.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    QUENCHED_BELOW_LOGSSFR,
    SFR_CLASS_QUENCHED,
    SFR_CLASS_STAR_FORMING,
    SFR_CLASS_UNKNOWN,
)
from euclid_polish.sky.generation.priors.euclid_galaxy_prior import ConditionalRadiusLaw
from euclid_polish_lab.sky.observation.calibration_release import active_release

#: Color-training rows need this VIS 2FWHM S/N: below it the VIS flux sits
#: in the ratio DENOMINATOR at its own noise level, so the measured ratios
#: blow up non-Gaussianly and carry no color information. Fainter generated
#: magnitudes terminal-pool at the deepest rows above this floor.
COLOR_SFR_VIS_SNR_FLOOR = 5.0
#: Bin width in which the share of galaxies above the floor is counted, in magnitudes.
_FLOOR_SHARE_BIN_MAG = 0.1
#: log10 sSFR at or above which the PHZ physical fit is pathological.
COLOR_SFR_PATHOLOGICAL_LOGSSFR = -8.2

_RATIO_COLUMNS = ("y", "j", "h")
COLOR_SFR_SELECTION = (
    "cached Q1 MER+PHZ rows with VIS_DET = 1, DET_QUALITY_FLAG < 4, "
    "non-spurious retained flags/probability, POINT_LIKE_PROB < 0.5, "
    "positive FLUX_VIS_2FWHM_APER with S/N >= "
    f"{COLOR_SFR_VIS_SNR_FLOOR:g} (the VIS flux sits in the ratio "
    "denominator, so below its own noise the measured colours are "
    "meaningless), and finite NISP 2FWHM aperture fluxes with positive "
    "reported errors; negative NISP fluxes are kept (forced photometry); "
    "no NISP magnitude cutoff and no PHZ_GAL_PROB gate"
)
COLOR_SFR_WEIGHT_POLICY = "1 - POINT_LIKE_PROB"


def _optional_float(row: dict[str, str], key: str) -> float | None:
    text = str(row.get(key) or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return float("nan")


class ColorSFRRows(NamedTuple):
    """The color-model row selection, one array entry per selected row.

    ``resolved`` marks a usable circularized Sérsic radius; unresolved rows
    carry the radius-law median in ``log_radius``. Rows without a usable PHZ
    physical fit carry NaN ``log_sfr`` and class ``SFR_CLASS_UNKNOWN``.
    ``representative_mag`` is the faintest magnitude down to which the rows
    stand for all galaxies (:func:`representative_magnitude`).
    """

    magnitude: np.ndarray
    log_radius: np.ndarray
    resolved: np.ndarray
    ratio: np.ndarray
    ratio_var: np.ndarray
    weight: np.ndarray
    log_sfr: np.ndarray
    sfr_valid: np.ndarray
    sfr_class: np.ndarray
    catalog_rows: int
    vis_snr: np.ndarray
    representative_mag: float = math.inf


class _Row(NamedTuple):
    """One row that may lack only the VIS S/N; the fields are the columns of :class:`ColorSFRRows`."""

    magnitude: float
    log_radius: float
    resolved: bool
    ratio: tuple[float, ...]
    ratio_var: tuple[float, ...]
    weight: float
    log_sfr: float
    sfr_valid: bool
    sfr_class: int
    vis_snr: float


_COLUMN_TYPES: dict[str, Any] = {"resolved": bool, "sfr_valid": bool, "sfr_class": np.uint8}


def _absent_or_zero(flag: float | None) -> bool:
    return flag is None or flag == 0.0


def _is_trusted_galaxy(row: dict[str, str], point_like_probability: float) -> bool:
    """Detected in VIS, clean, not spurious and not a star."""
    det_quality_flag = float(row["det_quality_flag"])
    spurious_probability = float(row["spurious_prob"])
    return bool(
        float(row["vis_det"]) == 1.0
        and np.isfinite(det_quality_flag)
        and det_quality_flag < 4.0
        and np.isfinite(spurious_probability)
        and spurious_probability <= 0.5
        and np.isfinite(point_like_probability)
        and 0.0 <= point_like_probability < 0.5
        and _absent_or_zero(_optional_float(row, "flag_vis"))
        and _absent_or_zero(_optional_float(row, "spurious_flag"))
        and _optional_float(row, "point_like_flag") != 1.0
    )


def _circularized_radius(row: dict[str, str]) -> float | None:
    """The VIS Sersic radius in arcseconds, or ``None`` without a usable fit."""
    radius = _optional_float(row, "morph_sersic_vis_radius_arcsec")
    axis_ratio = _optional_float(row, "morph_sersic_vis_axis_ratio")
    flags = _optional_float(row, "morph_sersic_visnir_flags")
    if radius is None or axis_ratio is None:
        return None
    if not (
        np.isfinite(radius)
        and radius > 0.0
        and np.isfinite(axis_ratio)
        and 0.0 < axis_ratio <= 1.0
        and (flags is None or active_release().sersic_flags_ok(flags))
    ):
        return None
    circularized = radius * math.sqrt(axis_ratio)
    return circularized if 0.03 <= circularized < 10.0 else None


def _star_formation(row: dict[str, str]) -> tuple[float, int]:
    """Log SFR and activity class; NaN and unknown without a usable PHZ physical fit."""
    sfr = _optional_float(row, "phz_pp_median_sfr")
    mass = _optional_float(row, "phz_pp_median_stellarmass")
    if (
        sfr is None or mass is None
        or not (np.isfinite(sfr) and np.isfinite(mass))
        or not _absent_or_zero(_optional_float(row, "phz_phys_flags"))
        or not _absent_or_zero(_optional_float(row, "phz_phys_quality_flag"))
        or sfr - mass >= COLOR_SFR_PATHOLOGICAL_LOGSSFR
    ):
        return float("nan"), SFR_CLASS_UNKNOWN
    quenched = sfr - mass < QUENCHED_BELOW_LOGSSFR
    return float(sfr), SFR_CLASS_QUENCHED if quenched else SFR_CLASS_STAR_FORMING


def _select_row(row: dict[str, str], radius_law: ConditionalRadiusLaw) -> _Row | None:
    """The row of one catalog line, or ``None`` if the selection rejects it for more than its VIS S/N."""
    try:
        flux_vis = float(row["flux_vis_2fwhm_aper_uJy"])
        error_vis = float(row["fluxerr_vis_2fwhm_aper_uJy"])
        point_like_probability = float(row["point_like_prob"])
        trusted = _is_trusted_galaxy(row, point_like_probability)
        nisp_flux = [float(row[f"flux_{band}_2fwhm_aper_uJy"]) for band in _RATIO_COLUMNS]
        nisp_error = [float(row[f"fluxerr_{band}_2fwhm_aper_uJy"]) for band in _RATIO_COLUMNS]
    except (KeyError, TypeError, ValueError):
        return None
    if not (
        trusted
        and np.isfinite(flux_vis) and flux_vis > 0.0
        and np.isfinite(error_vis) and error_vis > 0.0
        and np.isfinite(nisp_flux).all()
        and np.isfinite(nisp_error).all()
        and min(nisp_error) > 0.0
    ):
        return None
    ratio = tuple(flux / flux_vis for flux in nisp_flux)
    magnitude = float(uJy_to_ab_mag(flux_vis))
    radius = _circularized_radius(row)
    log_sfr, sfr_class = _star_formation(row)
    return _Row(
        magnitude=magnitude,
        log_radius=float(radius_law.mean(magnitude)) if radius is None else math.log10(radius),
        resolved=radius is not None,
        ratio=ratio,
        ratio_var=tuple(
            (error**2 + value**2 * error_vis**2) / flux_vis**2
            for value, error in zip(ratio, nisp_error, strict=True)
        ),
        weight=1.0 - point_like_probability,
        log_sfr=log_sfr,
        sfr_valid=sfr_class != SFR_CLASS_UNKNOWN,
        sfr_class=sfr_class,
        vis_snr=flux_vis / error_vis,
    )


def representative_magnitude(magnitude: np.ndarray, selected: np.ndarray) -> float:
    """The magnitude beyond which fewer than half of the galaxies reach the VIS S/N floor.

    The few that still reach it have unusually small errors and are no fair sample of the galaxies of
    their magnitude: in Q1, 17% of them are red (VIS-H > 2.5) at VIS 26, and 3% of all galaxies there.

    Parameters
    ----------
    magnitude : ndarray, (n,)
        VIS magnitudes of the galaxies, whatever their S/N.
    selected : ndarray of bool, (n,)
        Which of them reach the floor.

    Returns
    -------
    float
        A bin edge on the faint side of the most populated bin; infinite if the share never falls below half.
    """
    index = np.floor(magnitude / _FLOOR_SHARE_BIN_MAG).astype(np.int64)
    first = int(index.min())
    every = np.bincount(index - first)
    passing = np.bincount(index[selected] - first, minlength=every.size)
    peak = int(np.argmax(passing))
    sparse = np.flatnonzero(2 * passing[peak:] < every[peak:])
    return float((first + peak + sparse[0]) * _FLOOR_SHARE_BIN_MAG) if sparse.size else math.inf


def read_color_sfr_rows(
    catalog_path: str | Path,
    *,
    radius_law: ConditionalRadiusLaw,
) -> ColorSFRRows:
    """Stream the cached catalog and apply the color-model row selection."""
    catalog_path = Path(catalog_path)
    if not catalog_path.is_file():
        raise ValueError("A cached Euclid population catalogue is required")
    columns: dict[str, list[Any]] = {name: [] for name in _Row._fields}
    magnitude: list[float] = []
    reaches_floor: list[bool] = []
    catalog_rows = 0
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        for line in csv.DictReader(handle):
            catalog_rows += 1
            selected = _select_row(line, radius_law)
            if selected is None:
                continue
            magnitude.append(selected.magnitude)
            reaches_floor.append(selected.vis_snr >= COLOR_SFR_VIS_SNR_FLOOR)
            if reaches_floor[-1]:
                for column, value in zip(columns.values(), selected, strict=True):
                    column.append(value)
    arrays: dict[str, Any] = {
        name: np.asarray(values, dtype=_COLUMN_TYPES.get(name, np.float64))
        for name, values in columns.items()
    }
    for name in ("ratio", "ratio_var"):
        arrays[name] = arrays[name].reshape(-1, len(_RATIO_COLUMNS))
    rows = ColorSFRRows(**arrays, catalog_rows=catalog_rows)
    if not magnitude:
        return rows
    return rows._replace(
        representative_mag=representative_magnitude(np.asarray(magnitude), np.asarray(reaches_floor)))
