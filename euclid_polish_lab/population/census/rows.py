"""One census row per archive source: magnitudes, colors, classes and physical parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish_lab.population.archive import number
from euclid_polish_lab.population.census.columns import (
    APERTURE_BANDS,
    APERTURE_FWHM_MULTIPLES,
    EUCLID_MER_STUDY_COLUMNS,
    EUCLID_MORPHOLOGY_STUDY_COLUMNS,
)
from euclid_polish_lab.population.census.redshift_pdf import PHZ_PDF_GRID, rebin_redshift_pdf

#: Aperture multiple of the magnitudes, colors and signal-to-noise ratios.
_COLOR_MULTIPLE = 3
_BRACKETS = {("[", "]"), ("(", ")"), ("{", "}")}

#: Columns kept under their archive name.
_COPIED = (
    "vis_det", "det_quality_flag",
    "point_like_prob", "extended_prob", "spurious_prob", "blended_prob",
    "segmentation_area", "semimajor_axis", "ellipticity", "kron_radius", "fwhm",
    "mu_max", "mumax_minus_mag", "gal_ebv", "gaia_match_quality",
    *EUCLID_MER_STUDY_COLUMNS, *EUCLID_MORPHOLOGY_STUDY_COLUMNS,
    "phz_star_prob", "phz_gal_prob", "phz_qso_prob", "phz_classification",
    "phz_median", "phz_mode_1", "phz_mode_1_area", "phz_mode_2", "phz_mode_2_area",
    "phz_flags", "phz_phys_flags", "phz_phys_quality_flag",
)
#: Physical parameters with a median and a 16-84% interval.
_PHYSICAL = ("redshift", "stellarmass", "sfr", "sfhage", "mu", "mv", "mj", "mvis")


@dataclass(frozen=True)
class CensusSource:
    """The cached row of a source, and its redshift probability on the fit grid when it has one."""

    row: dict[str, Any]
    redshift_pdf: np.ndarray | None


def census_source(raw: Any) -> CensusSource | None:
    """The census entry of an archive row; ``None`` without a positive VIS PSF flux."""
    flux = number(raw, "flux_vis_psf")
    if flux is None or flux <= 0:
        return None
    flux_error = number(raw, "fluxerr_vis_psf")
    gaia_id = _gaia_id(raw)
    redshift = rebin_redshift_pdf(result_vector(raw, "phz_pdf", PHZ_PDF_GRID.size))
    row = {
        "object_id": str(raw["object_id"]),
        "gaia_id": gaia_id,
        "type": _source_type(raw),
        "ra": number(raw, "right_ascension"),
        "dec": number(raw, "declination"),
        "flux_vis_psf_uJy": flux,
        "fluxerr_vis_psf_uJy": flux_error,
        "vis_snr": _ratio(flux, flux_error),
        **_aperture_photometry(raw),
        "flux_detection_total_uJy": number(raw, "flux_detection_total"),
        "fluxerr_detection_total_uJy": number(raw, "fluxerr_detection_total"),
        "flux_vis_sersic_uJy": number(raw, "flux_vis_sersic"),
        "fluxerr_vis_sersic_uJy": number(raw, "fluxerr_vis_sersic"),
        "gaia_matched": 1.0 if gaia_id is not None else 0.0,
        "deblended": 1.0 if number(raw, "deblended_flag") == 1 else 0.0,
        **{name: number(raw, name) for name in _COPIED},
        "phz_pdf_valid": 1.0 if redshift is not None else 0.0,
        "phz_pdf_retained_mass": redshift.retained if redshift is not None else None,
        **_physical_parameters(raw),
    }
    return CensusSource(row, None if redshift is None else redshift.probability)


def result_vector(raw: Any, key: str, length: int) -> np.ndarray | None:
    """A vector column of ``length`` finite values; ``None`` when it is absent, masked or damaged.

    The TAP answer has vectors as arrays or as text such as ``[1.0, 2.5]``.
    """
    try:
        value = raw[key]
    except (KeyError, IndexError, TypeError):
        return None
    if value is None or np.ma.is_masked(value):
        return None
    try:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, str):
            text = value.strip()
            if len(text) >= 2 and (text[0], text[-1]) in _BRACKETS:
                text = text[1:-1]
            value = text.replace(",", " ").split()
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    return vector if vector.size == length and np.isfinite(vector).all() else None


def _source_type(raw: Any) -> str:
    if number(raw, "point_like_flag") == 1:
        return "star"
    return "galaxy" if number(raw, "extended_flag") == 1 else "unknown"


def _gaia_id(raw: Any) -> str | None:
    try:
        text = str(raw["gaia_id"]).strip()
    except (KeyError, IndexError, TypeError):
        return None
    return text if text and text not in {"--", "nan"} else None


def _aperture_photometry(raw: Any) -> dict[str, float | None]:
    """The aperture fluxes, and the magnitudes, colors and ratios of the color aperture."""
    columns: dict[str, float | None] = {}
    for band in APERTURE_BANDS:
        for multiple in APERTURE_FWHM_MULTIPLES:
            for kind in ("flux", "fluxerr"):
                name = f"{kind}_{band}_{multiple}fwhm_aper"
                columns[f"{name}_uJy"] = number(raw, name)
    magnitudes = {}
    for band in APERTURE_BANDS:
        flux = columns[f"flux_{band}_{_COLOR_MULTIPLE}fwhm_aper_uJy"]
        error = columns[f"fluxerr_{band}_{_COLOR_MULTIPLE}fwhm_aper_uJy"]
        columns[f"flux_{band}_aper_uJy"] = flux
        columns[f"fluxerr_{band}_aper_uJy"] = error
        columns[f"aper_{band}_snr"] = _ratio(flux, error)
        magnitudes[band] = float(uJy_to_ab_mag(flux)) if flux is not None and flux > 0 else None
    return columns | {
        "mag_vis": magnitudes["vis"],
        "mag_y_e": magnitudes["y"],
        "mag_j_e": magnitudes["j"],
        "mag_h_e": magnitudes["h"],
        "vis_y_color": _difference(magnitudes["vis"], magnitudes["y"]),
        "y_j_color": _difference(magnitudes["y"], magnitudes["j"]),
        "j_h_color": _difference(magnitudes["j"], magnitudes["h"]),
    }


def _physical_parameters(raw: Any) -> dict[str, float | None]:
    columns: dict[str, float | None] = {}
    for name in _PHYSICAL:
        interval = result_vector(raw, f"phz_pp_68_{name}", 2)
        columns[f"phz_pp_median_{name}"] = number(raw, f"phz_pp_median_{name}")
        columns[f"phz_pp_{name}_p16"] = None if interval is None else float(interval[0])
        columns[f"phz_pp_{name}_p84"] = None if interval is None else float(interval[1])
    return columns


def _ratio(flux: float | None, error: float | None) -> float | None:
    return flux / error if flux is not None and error is not None and error > 0 else None


def _difference(left: float | None, right: float | None) -> float | None:
    return left - right if left is not None and right is not None else None
