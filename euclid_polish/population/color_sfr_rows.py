"""Select the Euclid Q1 catalogue rows that train the conditional colour+SFR forest.

Row selection deliberately keeps the faint end. MER NISP photometry is forced
at the VIS position, so negative NISP aperture fluxes are unbiased noisy
measurements and are KEPT — filtering them would truncation-bias the faint
colour distribution. Only a non-positive VIS flux (the detection band) drops a
row. Colours live in NISP/VIS flux-ratio space with per-row noise variances
propagated from the catalogue flux errors; the sampler deconvolves them at
draw time.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish.population.conditional_color_sfr import (
    COLOR_SFR_ACTIVITY_THRESHOLD_LOGSSFR,
    COLOR_SFR_PATHOLOGICAL_LOGSSFR,
    COLOR_SFR_VIS_SNR_FLOOR,
    SFR_CLASS_QUENCHED,
    SFR_CLASS_STAR_FORMING,
    SFR_CLASS_UNKNOWN,
)
from euclid_polish.population.euclid_galaxy_prior import ConditionalRadiusLaw
from euclid_polish.sky.observation.calibration_release import active_release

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
    """The colour-model row selection, one array entry per selected row.

    ``resolved`` marks a usable circularized Sérsic radius; unresolved rows
    carry the radius-law median in ``log_radius``. Rows without a usable PHZ
    physical fit carry NaN ``log_sfr`` and class ``SFR_CLASS_UNKNOWN``.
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


def read_color_sfr_rows(
    catalog_path: str | Path,
    *,
    radius_law: ConditionalRadiusLaw,
) -> ColorSFRRows:
    """Stream the cached catalogue and apply the colour-model row selection."""
    catalog_path = Path(catalog_path)
    if not catalog_path.is_file():
        raise ValueError("A cached Euclid population catalogue is required")

    magnitude: list[float] = []
    log_radius: list[float] = []
    resolved: list[bool] = []
    ratio: list[tuple[float, float, float]] = []
    ratio_var: list[tuple[float, float, float]] = []
    weight: list[float] = []
    log_sfr: list[float] = []
    sfr_valid: list[bool] = []
    sfr_class: list[int] = []
    vis_snr: list[float] = []
    catalog_rows = 0
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            catalog_rows += 1
            try:
                flux_vis = float(row["flux_vis_2fwhm_aper_uJy"])
                fluxerr_vis = float(row["fluxerr_vis_2fwhm_aper_uJy"])
                vis_det = float(row["vis_det"])
                det_quality_flag = float(row["det_quality_flag"])
                spurious_probability = float(row["spurious_prob"])
                point_like_probability = float(row["point_like_prob"])
            except (KeyError, TypeError, ValueError):
                continue
            flag_vis = _optional_float(row, "flag_vis")
            spurious_flag = _optional_float(row, "spurious_flag")
            point_like_flag = _optional_float(row, "point_like_flag")
            if not (
                np.isfinite(flux_vis)
                and flux_vis > 0.0
                and np.isfinite(fluxerr_vis)
                and fluxerr_vis > 0.0
                and flux_vis / fluxerr_vis >= COLOR_SFR_VIS_SNR_FLOOR
                and vis_det == 1.0
                and np.isfinite(det_quality_flag)
                and det_quality_flag < 4.0
                and np.isfinite(spurious_probability)
                and spurious_probability <= 0.5
                and np.isfinite(point_like_probability)
                and 0.0 <= point_like_probability < 0.5
                and (flag_vis is None or flag_vis == 0.0)
                and (spurious_flag is None or spurious_flag == 0.0)
                and (point_like_flag is None or point_like_flag != 1.0)
            ):
                continue
            try:
                nisp_flux = tuple(
                    float(row[f"flux_{band}_2fwhm_aper_uJy"])
                    for band in _RATIO_COLUMNS
                )
                nisp_error = tuple(
                    float(row[f"fluxerr_{band}_2fwhm_aper_uJy"])
                    for band in _RATIO_COLUMNS
                )
            except (KeyError, TypeError, ValueError):
                continue
            if not all(
                np.isfinite(flux) and np.isfinite(error) and error > 0.0
                for flux, error in zip(nisp_flux, nisp_error, strict=True)
            ):
                continue
            galaxy_weight = 1.0 - point_like_probability
            row_ratio = tuple(flux / flux_vis for flux in nisp_flux)
            row_variance = tuple(
                (error**2 + value**2 * fluxerr_vis**2) / flux_vis**2
                for value, error in zip(row_ratio, nisp_error, strict=True)
            )
            row_magnitude = float(uJy_to_ab_mag(flux_vis))

            morph_radius = _optional_float(
                row, "morph_sersic_vis_radius_arcsec",
            )
            morph_axis_ratio = _optional_float(
                row, "morph_sersic_vis_axis_ratio",
            )
            morph_flags = _optional_float(row, "morph_sersic_visnir_flags")
            row_resolved = bool(
                morph_radius is not None
                and morph_axis_ratio is not None
                and np.isfinite(morph_radius)
                and morph_radius > 0.0
                and np.isfinite(morph_axis_ratio)
                and 0.0 < morph_axis_ratio <= 1.0
                and (morph_flags is None or active_release().sersic_flags_ok(morph_flags))
            )
            if row_resolved:
                circularized = morph_radius * math.sqrt(morph_axis_ratio)
                row_resolved = 0.03 <= circularized < 10.0
            if row_resolved:
                row_log_radius = math.log10(circularized)
            else:
                row_log_radius = float(radius_law.mean(row_magnitude))

            sfr = _optional_float(row, "phz_pp_median_sfr")
            mass = _optional_float(row, "phz_pp_median_stellarmass")
            phys_flags = _optional_float(row, "phz_phys_flags")
            phys_quality = _optional_float(row, "phz_phys_quality_flag")
            row_sfr_valid = bool(
                sfr is not None and mass is not None
                and np.isfinite(sfr) and np.isfinite(mass)
                and (phys_flags is None or phys_flags == 0.0)
                and (phys_quality is None or phys_quality == 0.0)
                and (sfr - mass) < COLOR_SFR_PATHOLOGICAL_LOGSSFR
            )
            if row_sfr_valid:
                row_class = (
                    SFR_CLASS_QUENCHED
                    if (sfr - mass) < COLOR_SFR_ACTIVITY_THRESHOLD_LOGSSFR
                    else SFR_CLASS_STAR_FORMING
                )
                row_log_sfr = float(sfr)
            else:
                row_class = SFR_CLASS_UNKNOWN
                row_log_sfr = float("nan")

            magnitude.append(row_magnitude)
            log_radius.append(row_log_radius)
            resolved.append(row_resolved)
            ratio.append(row_ratio)
            ratio_var.append(row_variance)
            weight.append(galaxy_weight)
            log_sfr.append(row_log_sfr)
            sfr_valid.append(row_sfr_valid)
            sfr_class.append(row_class)
            vis_snr.append(flux_vis / fluxerr_vis)

    return ColorSFRRows(
        magnitude=np.asarray(magnitude, dtype=np.float64),
        log_radius=np.asarray(log_radius, dtype=np.float64),
        resolved=np.asarray(resolved, dtype=bool),
        ratio=np.asarray(ratio, dtype=np.float64).reshape(-1, 3),
        ratio_var=np.asarray(ratio_var, dtype=np.float64).reshape(-1, 3),
        weight=np.asarray(weight, dtype=np.float64),
        log_sfr=np.asarray(log_sfr, dtype=np.float64),
        sfr_valid=np.asarray(sfr_valid, dtype=bool),
        sfr_class=np.asarray(sfr_class, dtype=np.uint8),
        catalog_rows=catalog_rows,
        vis_snr=np.asarray(vis_snr, dtype=np.float64),
    )
