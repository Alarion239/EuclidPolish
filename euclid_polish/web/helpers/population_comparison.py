"""Cached real-Euclid versus synthetic-sky population diagnostics.

The expensive image pass is deliberately streaming: one 256-pixel field is
loaded, sampled, Fourier-transformed, and released before the next field.  The
result is a small JSON artifact consumed by the React comparison page.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from astropy import table as astropy_table
from astroquery.esa.euclid import Euclid
from scipy.special import ndtr

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import archive_fields
from euclid_polish.image.tfio import deserialize_image
from euclid_polish.io import fs_stamp
from euclid_polish.photometry import (
    electrons_to_ab_mag,
    uJy_to_ab_mag,
)
from euclid_polish.population.joint_galaxy import LF_Z_EDGES
from euclid_polish.sky.generation.source_catalog import (
    read_sources,
    source_is_off_field,
)
from euclid_polish.sky.observation.calibration_release import (
    active_release,
    population_dir,
)
from euclid_polish.web.helpers.paths import _sky_records_local_dir
from euclid_polish.web.helpers.tng_prior import (
    DetectionAccumulator,
    detection_payload,
)

# 12: the real reference leaves out the star-avoiding archive centre tiles.
VERSION = 12
CATALOG_VERSION = 7
PHZ_PDF_GRID = np.linspace(0.0, 6.0, 601, dtype=np.float64)
BANDS = ("VIS", "Y_E", "J_E", "H_E")
APERTURE_BANDS = ("vis", "y", "j", "h")
APERTURE_FWHM_MULTIPLES = (1, 2, 3, 4)

# Curated archive columns retained for later science even when the active
# population fit does not consume them yet. Keys are stable cache-column names;
# values are the Q1 archive column names. Keep this explicit rather than using
# SELECT * (the MER main and morphology tables contain hundreds of columns).
EUCLID_MER_STUDY_COLUMNS = {
    "flag_vis": "flag_vis",
    "point_like_flag": "point_like_flag",
    "extended_flag": "extended_flag",
    "spurious_flag": "spurious_flag",
    "deblended_flag": "deblended_flag",
    "flux_segmentation_uJy": "flux_segmentation",
    "fluxerr_segmentation_uJy": "fluxerr_segmentation",
    "flux_y_sersic_uJy": "flux_y_sersic",
    "fluxerr_y_sersic_uJy": "fluxerr_y_sersic",
    "flux_j_sersic_uJy": "flux_j_sersic",
    "fluxerr_j_sersic_uJy": "fluxerr_j_sersic",
    "flux_h_sersic_uJy": "flux_h_sersic",
    "fluxerr_h_sersic_uJy": "fluxerr_h_sersic",
    "semimajor_axis_err": "semimajor_axis_err",
    "position_angle_deg": "position_angle",
    "position_angle_err_deg": "position_angle_err",
    "ellipticity_err": "ellipticity_err",
    "kron_radius_err": "kron_radius_err",
    "gal_ebv_err": "gal_ebv_err",
}

EUCLID_MORPHOLOGY_STUDY_COLUMNS = {
    "morph_concentration": "concentration",
    "morph_concentration_err": "concentration_err",
    "morph_asymmetry": "asymmetry",
    "morph_asymmetry_err": "asymmetry_err",
    "morph_smoothness": "smoothness",
    "morph_smoothness_err": "smoothness_err",
    "morph_gini": "gini",
    "morph_gini_err": "gini_err",
    "morph_moment_20": "moment_20",
    "morph_moment_20_err": "moment_20_err",
    "morph_sersic_visnir_reduced_chi2": "sersic_visnir_reduced_chi2",
    "morph_sersic_visnir_flags": "sersic_visnir_flags",
    "morph_sersic_vis_radius_arcsec": "sersic_sersic_vis_radius",
    "morph_sersic_vis_radius_err_arcsec": "sersic_sersic_vis_radius_err",
    "morph_sersic_vis_axis_ratio": "sersic_sersic_vis_axis_ratio",
    "morph_sersic_vis_axis_ratio_err": "sersic_sersic_vis_axis_ratio_err",
    "morph_sersic_vis_index": "sersic_sersic_vis_index",
    "morph_sersic_vis_index_err": "sersic_sersic_vis_index_err",
    "morph_sersic_nir_radius_arcsec": "sersic_sersic_nir_radius",
    "morph_sersic_nir_radius_err_arcsec": "sersic_sersic_nir_radius_err",
    "morph_sersic_nir_axis_ratio": "sersic_sersic_nir_axis_ratio",
    "morph_sersic_nir_axis_ratio_err": "sersic_sersic_nir_axis_ratio_err",
    "morph_sersic_nir_index": "sersic_sersic_nir_index",
    "morph_sersic_nir_index_err": "sersic_sersic_nir_index_err",
    "morph_sersic_angle_deg": "sersic_angle",
    "morph_sersic_angle_err_deg": "sersic_angle_err",
    "morph_disk_sersic_reduced_chi2": "disk_sersic_reduced_chi2",
    "morph_disk_sersic_flags": "disk_sersic_flags",
    "morph_disk_sersic_bulge_radius_arcsec": "disk_sersic_sersic_radius",
    "morph_disk_sersic_bulge_radius_err_arcsec": (
        "disk_sersic_sersic_radius_err"
    ),
    "morph_disk_sersic_bulge_axis_ratio": "disk_sersic_sersic_axis_ratio",
    "morph_disk_sersic_bulge_axis_ratio_err": (
        "disk_sersic_sersic_axis_ratio_err"
    ),
    "morph_disk_sersic_bulge_index": "disk_sersic_sersic_index",
    "morph_disk_sersic_bulge_index_err": "disk_sersic_sersic_index_err",
    "morph_disk_sersic_disk_radius_arcsec": "disk_sersic_disk_radius",
    "morph_disk_sersic_disk_radius_err_arcsec": "disk_sersic_disk_radius_err",
    "morph_disk_sersic_disk_axis_ratio": "disk_sersic_disk_axis_ratio",
    "morph_disk_sersic_disk_axis_ratio_err": "disk_sersic_disk_axis_ratio_err",
    "morph_disk_sersic_angle_deg": "disk_sersic_angle",
    "morph_disk_sersic_angle_err_deg": "disk_sersic_angle_err",
}
# What the cached census keeps. The multi-cone census concatenates the
# per-cone CSVs column for column, so one note describes both caches.
_PHOTOMETRY_NOTE = (
    "1, 2, 3, and 4 FWHM PSF-matched aperture fluxes/errors in VIS, "
    "Y, J, and H; legacy magnitudes and colours use 3 FWHM; VIS PSF, "
    "segmentation, detection-band Kron total, and four-band Sérsic "
    "fluxes are retained"
)
TILE_SIZE = 256
ANALYSIS_SIZE = 255
PIXEL_SCALE_ARCSEC = float(Config.VIS_PIXEL_SCALE_ARCSEC)
FIELD_AREA_ARCMIN2 = (TILE_SIZE * PIXEL_SCALE_ARCSEC / 60.0) ** 2
DEFAULT_CONE_RA = 267.4229
DEFAULT_CONE_DEC = 64.8873
DEFAULT_CONE_RADIUS_ARCMIN = math.sqrt((200 * FIELD_AREA_ARCMIN2) / math.pi)
MAX_CATALOG_ROWS = 50_000
SCALE_BOOTSTRAPS = 256
PIXEL_QUANTILES = (0.1, 1.0, 5.0, 16.0, 50.0, 84.0, 95.0, 99.0, 99.9)
FIELD_METRICS = (
    "mean",
    "median",
    "std",
    "robust_std",
    "p01",
    "p99",
    "zero_fraction",
    "negative_fraction",
)

_PARAM_META = {
    "objects_per_field": ("objects per field", "count"),
    "mag_vis": ("VIS magnitude", "AB mag"),
    "mag_y_e": ("Y_E magnitude", "AB mag"),
    "mag_j_e": ("J_E magnitude", "AB mag"),
    "mag_h_e": ("H_E magnitude", "AB mag"),
    "vis_y_color": ("VIS − Y colour", "AB mag"),
    "y_j_color": ("Y − J colour", "AB mag"),
    "j_h_color": ("J − H colour", "AB mag"),
    "flux_vis_e": ("VIS source flux", "e⁻ / stack"),
    "flux_y_e": ("Y source flux", "e⁻ / stack"),
    "flux_j_e": ("J source flux", "e⁻ / stack"),
    "flux_h_e": ("H source flux", "e⁻ / stack"),
    "flux_vis_psf_uJy": ("VIS PSF flux", "µJy"),
    "fluxerr_vis_psf_uJy": ("VIS PSF flux error", "µJy"),
    **{
        f"flux_{band}_{multiple}fwhm_aper_uJy": (
            f"{band.upper()} {multiple}-FWHM aperture flux", "µJy",
        )
        for band in APERTURE_BANDS
        for multiple in APERTURE_FWHM_MULTIPLES
    },
    **{
        f"fluxerr_{band}_{multiple}fwhm_aper_uJy": (
            f"{band.upper()} {multiple}-FWHM aperture flux error", "µJy",
        )
        for band in APERTURE_BANDS
        for multiple in APERTURE_FWHM_MULTIPLES
    },
    "flux_detection_total_uJy": ("detection-band Kron total flux", "µJy"),
    "fluxerr_detection_total_uJy": (
        "detection-band Kron total flux error", "µJy",
    ),
    "flux_vis_sersic_uJy": ("VIS Sérsic-model total flux", "µJy"),
    "fluxerr_vis_sersic_uJy": ("VIS Sérsic-model total flux error", "µJy"),
    "vis_det": ("VIS detection", "0 / 1"),
    "det_quality_flag": ("detection photometry quality", "bit mask"),
    "flux_vis_aper_uJy": ("VIS 3-FWHM aperture flux", "µJy"),
    "fluxerr_vis_aper_uJy": ("VIS 3-FWHM aperture flux error", "µJy"),
    "flux_y_aper_uJy": ("Y 3-FWHM aperture flux", "µJy"),
    "fluxerr_y_aper_uJy": ("Y 3-FWHM aperture flux error", "µJy"),
    "flux_j_aper_uJy": ("J 3-FWHM aperture flux", "µJy"),
    "fluxerr_j_aper_uJy": ("J 3-FWHM aperture flux error", "µJy"),
    "flux_h_aper_uJy": ("H 3-FWHM aperture flux", "µJy"),
    "fluxerr_h_aper_uJy": ("H 3-FWHM aperture flux error", "µJy"),
    "vis_snr": ("VIS PSF signal-to-noise", "ratio"),
    "aper_vis_snr": ("VIS aperture signal-to-noise", "ratio"),
    "aper_y_snr": ("Y aperture signal-to-noise", "ratio"),
    "aper_j_snr": ("J aperture signal-to-noise", "ratio"),
    "aper_h_snr": ("H aperture signal-to-noise", "ratio"),
    "point_like_prob": ("point-like probability", "probability"),
    "extended_prob": ("extended-source probability", "probability"),
    "spurious_prob": ("spurious-source probability", "probability"),
    "blended_prob": ("blended-source probability", "probability"),
    "segmentation_area": ("segmentation area", "VIS pixels"),
    "semimajor_axis": ("semi-major axis", "VIS pixels"),
    "ellipticity": ("ellipticity", "ratio"),
    "kron_radius": ("Kron radius", "VIS pixels"),
    "fwhm": ("photometry FWHM", "arcsec"),
    "mu_max": ("peak surface brightness", "mag / arcsec²"),
    "mumax_minus_mag": ("peak − total magnitude", "mag / arcsec²"),
    "gal_ebv": ("Galactic E(B−V)", "mag"),
    "gaia_match_quality": ("Gaia match quality", "score"),
    "gaia_matched": ("Gaia counterpart", "0 / 1"),
    "deblended": ("deblended source", "0 / 1"),
    "phz_star_prob": ("PHZ star probability", "probability"),
    "phz_gal_prob": ("PHZ galaxy probability", "probability"),
    "phz_qso_prob": ("PHZ QSO probability", "probability"),
    "phz_classification": ("PHZ accepted classes", "bit mask"),
    "phz_median": ("PHZ redshift median", "z"),
    "phz_mode_1": ("PHZ primary redshift mode", "z"),
    "phz_mode_1_area": ("PHZ primary-mode probability", "probability"),
    "phz_mode_2": ("PHZ secondary redshift mode", "z"),
    "phz_mode_2_area": ("PHZ secondary-mode probability", "probability"),
    "phz_flags": ("PHZ redshift flags", "bit mask"),
    "phz_pdf_valid": ("valid PHZ redshift PDF", "0 / 1"),
    "phz_pdf_retained_mass": ("PHZ PDF mass in model range", "probability"),
    "phz_phys_flags": ("PHZ physical-parameter flags", "bit mask"),
    "phz_phys_quality_flag": ("PHZ physical quality flag", "bit mask"),
    "phz_pp_median_redshift": ("PHZ physical redshift median", "z"),
    "phz_pp_redshift_p16": ("PHZ physical redshift 16th percentile", "z"),
    "phz_pp_redshift_p84": ("PHZ physical redshift 84th percentile", "z"),
    "phz_pp_median_stellarmass": ("PHZ stellar mass median", "log₁₀ M☉"),
    "phz_pp_stellarmass_p16": ("PHZ stellar mass 16th percentile", "log₁₀ M☉"),
    "phz_pp_stellarmass_p84": ("PHZ stellar mass 84th percentile", "log₁₀ M☉"),
    "phz_pp_median_sfr": ("PHZ SFR median", "log₁₀ M☉ / yr"),
    "phz_pp_sfr_p16": ("PHZ SFR 16th percentile", "log₁₀ M☉ / yr"),
    "phz_pp_sfr_p84": ("PHZ SFR 84th percentile", "log₁₀ M☉ / yr"),
    "phz_pp_median_sfhage": ("PHZ stellar age median", "yr"),
    "phz_pp_sfhage_p16": ("PHZ stellar age 16th percentile", "yr"),
    "phz_pp_sfhage_p84": ("PHZ stellar age 84th percentile", "yr"),
    "phz_pp_median_mu": ("PHZ rest-frame U magnitude", "AB mag"),
    "phz_pp_mu_p16": ("PHZ rest-frame U magnitude 16th percentile", "AB mag"),
    "phz_pp_mu_p84": ("PHZ rest-frame U magnitude 84th percentile", "AB mag"),
    "phz_pp_median_mv": ("PHZ rest-frame V magnitude", "AB mag"),
    "phz_pp_mv_p16": ("PHZ rest-frame V magnitude 16th percentile", "AB mag"),
    "phz_pp_mv_p84": ("PHZ rest-frame V magnitude 84th percentile", "AB mag"),
    "phz_pp_median_mj": ("PHZ rest-frame J magnitude", "AB mag"),
    "phz_pp_mj_p16": ("PHZ rest-frame J magnitude 16th percentile", "AB mag"),
    "phz_pp_mj_p84": ("PHZ rest-frame J magnitude 84th percentile", "AB mag"),
    "phz_pp_median_mvis": ("PHZ rest-frame VIS magnitude", "AB mag"),
    "phz_pp_mvis_p16": ("PHZ rest-frame VIS magnitude 16th percentile", "AB mag"),
    "phz_pp_mvis_p84": ("PHZ rest-frame VIS magnitude 84th percentile", "AB mag"),
    "z": ("redshift", "z"),
    "re_arcsec": ("half-light radius", "arcsec"),
    "logmass": ("stellar mass", "log₁₀ M☉"),
    "mass_scale": ("TNG mass scale", "ratio"),
}

_SHARED_PARAMETERS = {
    "mag_vis": ("VIS magnitude", "AB mag"),
    "mag_y_e": ("Y_E magnitude", "AB mag"),
    "mag_j_e": ("J_E magnitude", "AB mag"),
    "mag_h_e": ("H_E magnitude", "AB mag"),
    "vis_y_color": ("VIS − Y colour", "AB mag"),
    "y_j_color": ("Y − J colour", "AB mag"),
    "j_h_color": ("J − H colour", "AB mag"),
}


def cache_dir() -> Path:
    """Q1: ``population_comparison``; DR1 calibration runs: its ``dr1`` folder."""
    return population_dir()


def comparison_path() -> Path:
    return cache_dir() / "comparison.json"


def euclid_catalog_path() -> Path:
    return cache_dir() / "euclid_population.csv"


def euclid_catalog_meta_path() -> Path:
    return cache_dir() / "euclid_population_meta.json"


def euclid_phz_pdf_path() -> Path:
    return cache_dir() / "euclid_population_phz_pdf.npz"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open() as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def read_comparison() -> dict[str, Any] | None:
    payload = _read_json(comparison_path())
    return payload if payload and payload.get("version") == VERSION else None


def read_previous_comparison() -> dict[str, Any] | None:
    """The cache built at an older schema (read-only), or None. It keeps the
    last measured statistics visible behind a stale badge until a rebuild;
    a payload without its field statistics is not shown."""
    payload = _read_json(comparison_path())
    if not payload or payload.get("version") == VERSION:
        return None
    return payload if isinstance(payload.get("fields"), dict) else None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(temporary, path)


def _result_vector(raw: Any, key: str, length: int) -> np.ndarray | None:
    """Return one finite archive vector without leaking masked values."""
    try:
        value = raw[key]
    except (KeyError, IndexError, TypeError):
        return None
    if value is None or np.ma.is_masked(value):
        return None
    try:
        if isinstance(value, (str, bytes, np.bytes_)):
            text = (
                value.decode("utf-8")
                if isinstance(value, (bytes, np.bytes_)) else value
            ).strip()
            if len(text) >= 2 and (text[0], text[-1]) in {
                ("[", "]"), ("(", ")"), ("{", "}"),
            }:
                text = text[1:-1]
            tokens = text.replace(",", " ").split()
            array = np.asarray(tokens, dtype=np.float64).reshape(-1)
        else:
            array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size != length or not np.isfinite(array).all():
        return None
    return array


def _rebin_phz_pdf(value: np.ndarray | None) -> tuple[np.ndarray | None, float]:
    """Compress the fixed Q1 601-point redshift PDF onto the fit grid."""
    if value is None or np.any(value < 0.0):
        return None, 0.0
    total = float(np.sum(value))
    if not math.isfinite(total) or total <= 0.0:
        return None, 0.0
    probability = value / total
    rebinned = np.histogram(
        PHZ_PDF_GRID, bins=LF_Z_EDGES, weights=probability,
    )[0].astype(np.float64)
    retained = float(np.sum(rebinned))
    if not math.isfinite(retained) or retained <= 0.0:
        return None, 0.0
    rebinned /= retained
    if not np.isfinite(rebinned).all() or np.any(rebinned < 0.0):
        return None, 0.0
    return rebinned.astype(np.float32), retained


def _write_phz_pdf_cache(
    path: Path, object_ids: list[str], probability: list[np.ndarray],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    matrix = (
        np.stack(probability).astype(np.float32)
        if probability else np.empty((0, len(LF_Z_EDGES) - 1), np.float32)
    )
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            object_id=np.asarray(object_ids, dtype=str),
            probability=matrix,
            z_edges=np.asarray(LF_Z_EDGES, dtype=np.float64),
        )
    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    os.replace(temporary, path)
    return digest


def _summary_redshift_pdf(row: dict[str, Any]) -> np.ndarray | None:
    """Approximate one PDF from cached PHZ modes without archive access."""
    components: list[tuple[float, float]] = []
    for center_key, area_key in (
        ("phz_mode_1", "phz_mode_1_area"),
        ("phz_mode_2", "phz_mode_2_area"),
    ):
        center = _finite(row.get(center_key))
        area = _finite(row.get(area_key))
        if (
            center is not None and LF_Z_EDGES[0] <= center <= LF_Z_EDGES[-1]
            and area is not None and area > 0.0
        ):
            components.append((center, area))
    median = _finite(row.get("phz_median"))
    if not components and median is not None and LF_Z_EDGES[0] <= median <= LF_Z_EDGES[-1]:
        components.append((median, 1.0))
    if not components:
        return None

    result = np.zeros(LF_Z_EDGES.size - 1, dtype=np.float64)
    total_weight = sum(weight for _center, weight in components)
    for center, weight in components:
        # This is deliberately broader than one cached bin. It is a diagnostic
        # approximation, not a replacement for the archived 601-point PDF.
        sigma = max(0.05 * (1.0 + center), 0.5 * np.median(np.diff(LF_Z_EDGES)))
        result += (weight / total_weight) * (
            ndtr((LF_Z_EDGES[1:] - center) / sigma)
            - ndtr((LF_Z_EDGES[:-1] - center) / sigma)
        )
    retained = float(np.sum(result))
    if not math.isfinite(retained) or retained <= 0.0:
        return None
    result /= retained
    return result.astype(np.float32)


def recover_phz_pdf_cache_from_summaries(
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Build diagnostic PDFs from the PHZ scalar summaries already cached.

    This performs no archive request. Reconstructed PDFs remain explicitly
    ineligible for activation because their within-mode shapes are assumed.
    """
    catalog_path = euclid_catalog_path()
    meta_path = euclid_catalog_meta_path()
    meta = _read_json(meta_path)
    if not catalog_path.is_file() or not meta:
        raise FileNotFoundError("No cached Euclid MER + PHZ catalogue is available")
    total = int(meta.get("rows") or 0)
    object_ids: list[str] = []
    probability: list[np.ndarray] = []
    recovered_weight = 0.0
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=1):
            magnitude = _finite(row.get("mag_vis"))
            galaxy_probability = _finite(row.get("phz_gal_prob"))
            point_probability = _finite(row.get("point_like_prob"))
            if (
                magnitude is not None and magnitude < 24.5
                and galaxy_probability is not None
                and 0.0 <= galaxy_probability <= 1.0
                and point_probability is not None
                and 0.0 <= point_probability <= 1.0
            ):
                reconstructed = _summary_redshift_pdf(row)
                object_id = str(row.get("object_id") or "")
                if reconstructed is not None and object_id:
                    object_ids.append(object_id)
                    probability.append(reconstructed)
                    recovered_weight += galaxy_probability
            if progress and index % 50_000 == 0:
                progress(index, total, "recover PHZ PDFs from cached summaries")
    if not object_ids:
        raise ValueError("The cache contains no usable PHZ redshift summaries")

    digest = _write_phz_pdf_cache(
        euclid_phz_pdf_path(), object_ids, probability,
    )
    galaxy_weight = float((meta.get("phz_coverage") or {}).get("phz_galaxy_weight") or 0.0)
    updated = {
        **meta,
        "phz_pdf_cache": str(euclid_phz_pdf_path()),
        "phz_pdf_sha256": digest,
        "phz_pdf_rows": len(object_ids),
        "phz_pdf_source": "summary_reconstruction",
        "phz_pdf_activation_eligible": False,
        "phz_pdf_recovery": {
            "method": "Gaussian mixture from cached PHZ modes",
            "archive_query_performed": False,
            "recovered_galaxy_weight": recovered_weight,
            "recovered_fraction": (
                recovered_weight / galaxy_weight if galaxy_weight > 0.0 else 0.0
            ),
            "limitation": "mode widths are assumed; full 601-point PDFs were not available",
        },
    }
    _write_json(meta_path, updated)
    if progress:
        progress(total, total, "cached PHZ summary recovery complete")
    return updated


def read_phz_pdf_cache(path: str | Path | None = None) -> dict[str, np.ndarray]:
    source = Path(path) if path is not None else euclid_phz_pdf_path()
    with np.load(source, allow_pickle=False) as data:
        object_id = np.asarray(data["object_id"]).astype(str)
        probability = np.asarray(data["probability"], dtype=np.float64)
        z_edges = np.asarray(data["z_edges"], dtype=np.float64)
    if probability.shape != (object_id.size, z_edges.size - 1):
        raise ValueError("PHZ PDF cache arrays are not aligned")
    if (
        probability.size
        and (not np.isfinite(probability).all() or np.any(probability < 0.0))
    ):
        raise ValueError("PHZ PDF cache contains invalid probabilities")
    if probability.size and not np.allclose(
        np.sum(probability, axis=1), 1.0, rtol=1e-5, atol=1e-6,
    ):
        raise ValueError("PHZ PDF cache rows are not normalized")
    return {
        "object_id": object_id,
        "probability": probability,
        "z_edges": z_edges,
    }


def _phz_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible_weight = 0.0
    classified_weight = 0.0
    galaxy_weight = 0.0
    pdf_weight = 0.0
    physical_weight = 0.0
    qso_overlap_weight = 0.0
    pathological_weight = 0.0
    for row in rows:
        magnitude = _finite(row.get("mag_vis"))
        point_probability = _finite(row.get("point_like_prob"))
        if (
            magnitude is None or magnitude >= 24.5
            or point_probability is None or not 0.0 <= point_probability <= 1.0
        ):
            continue
        mer_weight = 1.0 - point_probability
        eligible_weight += mer_weight
        galaxy_probability = _finite(row.get("phz_gal_prob"))
        if galaxy_probability is None or not 0.0 <= galaxy_probability <= 1.0:
            continue
        classified_weight += mer_weight
        galaxy_weight += galaxy_probability
        if _finite(row.get("phz_pdf_valid")) == 1.0:
            pdf_weight += galaxy_probability
        qso_probability = _finite(row.get("phz_qso_prob"))
        if qso_probability is not None and 0.0 <= qso_probability <= 1.0:
            qso_overlap_weight += galaxy_probability * qso_probability
        mass = _finite(row.get("phz_pp_median_stellarmass"))
        sfr = _finite(row.get("phz_pp_median_sfr"))
        age = _finite(row.get("phz_pp_median_sfhage"))
        flags = _finite(row.get("phz_phys_flags"))
        quality = _finite(row.get("phz_phys_quality_flag"))
        intervals = [
            _finite(row.get(key))
            for key in (
                "phz_pp_stellarmass_p16", "phz_pp_stellarmass_p84",
                "phz_pp_sfr_p16", "phz_pp_sfr_p84",
                "phz_pp_sfhage_p16", "phz_pp_sfhage_p84",
            )
        ]
        if (
            mass is None or sfr is None or age is None
            or any(value is None for value in intervals)
            or flags != 0.0 or quality != 0.0
        ):
            continue
        specific_sfr = sfr - mass
        if specific_sfr >= -8.2:
            pathological_weight += galaxy_probability
            continue
        physical_weight += galaxy_probability
    return {
        "eligible_mer_galaxy_weight": eligible_weight,
        "classification_covered_mer_weight": classified_weight,
        "classification_fraction": (
            classified_weight / eligible_weight if eligible_weight > 0.0 else 0.0
        ),
        "phz_galaxy_weight": galaxy_weight,
        "valid_pdf_galaxy_weight": pdf_weight,
        "valid_pdf_fraction": pdf_weight / galaxy_weight if galaxy_weight > 0.0 else 0.0,
        "valid_physical_galaxy_weight": physical_weight,
        "valid_physical_fraction": (
            physical_weight / galaxy_weight if galaxy_weight > 0.0 else 0.0
        ),
        "pathological_ssfr_weight": pathological_weight,
        "qso_overlap_weight": qso_overlap_weight,
        "qso_overlap_fraction": (
            qso_overlap_weight / galaxy_weight if galaxy_weight > 0.0 else 0.0
        ),
    }


def _synthetic_paths(
    *,
    include_training: bool = False,
) -> tuple[list[Path], list[Path]]:
    root = Path(_sky_records_local_dir())
    records = [
        root / f"dirty_{subset}.tfrecord"
        for subset in ("test", "validate")
        if (root / f"dirty_{subset}.tfrecord").is_file()
    ]
    source_splits = ["test", "validate"]
    if include_training:
        source_splits.append("train")
    sources = [
        root / f"sources_{subset}.csv"
        for subset in source_splits
        if (root / f"sources_{subset}.csv").is_file()
    ]
    return records, sources


def _archive_provider() -> Any:
    """Return the shared, manifest-backed archive-field provider.

    The provider module is imported at the top of this file; this
    indirection is the seam tests patch to substitute a fake provider.
    """
    return archive_fields


def _archive_collection_state() -> dict[str, Any]:
    try:
        raw = _archive_provider().availability()
    except (ImportError, ModuleNotFoundError) as exc:
        return {
            "available": False,
            "valid": False,
            "ready": False,
            "current": False,
            "reasons": [f"multipoint archive provider is unavailable: {exc}"],
            "sample_count": 0,
            "comparison_sample_count": 0,
            "parent_count": 0,
            "fields": {},
            "bands": [],
            "tile_size": TILE_SIZE,
            "manifest_fingerprint": None,
            "collection_fingerprint": None,
        }
    if not isinstance(raw, dict):
        raise TypeError("archive_fields.availability() must return a mapping")
    return dict(raw)


def _archive_unavailable_reason(state: dict[str, Any]) -> str | None:
    if (
        state.get("valid")
        and state.get("ready")
        and state.get("complete")
        and state.get("current")
    ):
        return None
    reasons = state.get("reasons")
    if isinstance(reasons, list):
        text = "; ".join(str(reason) for reason in reasons if reason)
        if text:
            return text
    if not state.get("ready"):
        return "multipoint Euclid archive collection is not ready"
    if not state.get("complete"):
        return "multipoint Euclid archive collection is incomplete"
    return "multipoint Euclid archive collection is not current"


def _archive_source_summary(state: dict[str, Any]) -> dict[str, Any]:
    summary = state.get("source_summary")
    if isinstance(summary, dict):
        return dict(summary)
    keys = (
        "source_release",
        "source_plan_fingerprint",
        "source_manifest_sha256",
        "sample_count",
        "comparison_sample_count",
        "planned_sample_count",
        "parent_count",
        "fields",
        "bands",
        "tile_size",
    )
    return {key: state.get(key) for key in keys if state.get(key) is not None}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=64)
def _sha256_file_identity(
    path: str,
    device: int,
    inode: int,
    size: int,
    mtime_ns: int,
    ctime_ns: int,
) -> str:
    del device, inode, size, mtime_ns, ctime_ns
    return _sha256_file(Path(path))


def _input_file(path: Path, role: str) -> dict[str, Any]:
    stat = path.stat()
    resolved = path.resolve()
    digest = _sha256_file_identity(
        os.fspath(resolved),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    return {
        "role": role,
        "path": os.fspath(resolved),
        "size_bytes": int(stat.st_size),
        "sha256": digest,
    }


def _canonical_fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _synthetic_input_state() -> dict[str, Any]:
    records, current_sources = _synthetic_paths()
    _, all_sources = _synthetic_paths(include_training=True)
    record_files = [_input_file(path, path.stem) for path in records]
    current_source_files = [
        _input_file(path, path.stem) for path in current_sources
    ]
    training_source_files = [
        _input_file(path, path.stem)
        for path in all_sources
        if path not in current_sources
    ]
    identity = {
        "records": [
            {key: row[key] for key in ("role", "size_bytes", "sha256")}
            for row in record_files
        ],
        "current_sources": [
            {key: row[key] for key in ("role", "size_bytes", "sha256")}
            for row in current_source_files
        ],
        "training_sources": [
            {key: row[key] for key in ("role", "size_bytes", "sha256")}
            for row in training_source_files
        ],
    }
    return {
        **identity,
        "records": record_files,
        "current_sources": current_source_files,
        "training_sources": training_source_files,
        "fingerprint": _canonical_fingerprint(identity),
    }


def _comparison_input_state(
    archive_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    archive = archive_state or _archive_collection_state()
    synthetic = _synthetic_input_state()
    archive_identity = {
        "collection_fingerprint": archive.get("collection_fingerprint"),
    }
    identity = {
        "synthetic_fingerprint": synthetic["fingerprint"],
        "archive": archive_identity,
    }
    return {
        "fingerprint": _canonical_fingerprint(identity),
        "synthetic": synthetic,
        "archive": {
            **archive_identity,
            "ready": _archive_unavailable_reason(archive) is None,
            "manifest_fingerprint": archive.get("manifest_fingerprint"),
            "source_summary": _archive_source_summary(archive),
        },
    }


def _comparison_cache_state(inputs: dict[str, Any]) -> dict[str, Any]:
    cached = _read_json(comparison_path())
    cached_fingerprint = (
        cached.get("provenance", {}).get("input_fingerprint")
        if isinstance(cached, dict) else None
    )
    schema_current = bool(cached and cached.get("version") == VERSION)
    archive_ready = bool(
        inputs["archive"].get("ready")
        and inputs["archive"].get("collection_fingerprint")
    )
    fresh = bool(
        schema_current
        and archive_ready
        and cached_fingerprint == inputs["fingerprint"]
    )
    if cached is None:
        reason = "comparison cache has not been built"
    elif not schema_current:
        reason = "comparison cache uses an older schema"
    elif not archive_ready:
        reason = "multipoint Euclid archive collection is unavailable"
    elif cached_fingerprint != inputs["fingerprint"]:
        reason = "comparison inputs changed"
    else:
        reason = None
    return {
        "present": cached is not None,
        "schema_current": schema_current,
        "fresh": fresh,
        "reason": reason,
        "cached_input_fingerprint": cached_fingerprint,
        "current_input_fingerprint": inputs["fingerprint"],
    }


def availability() -> dict[str, Any]:
    records, source_csvs = _synthetic_paths()
    _, source_csvs_with_training = _synthetic_paths(include_training=True)
    archive = _archive_collection_state()
    inputs = _comparison_input_state(archive)
    synthetic_fields = sum(_count_tfrecord(path) for path in records)
    population_fields = _source_field_count(source_csvs)
    population_fields_with_training = _source_field_count(
        source_csvs_with_training
    )
    real_fields = int(archive.get("sample_count") or 0)
    # The statistics compare the offset tiles only (iter_comparison_fields:
    # the centre tiles avoid bright stars), so the chips and the lanes count
    # those; ``fields`` stays every stored sample.
    compared_fields = int(archive.get("comparison_sample_count") or real_fields)
    parent_count = int(archive.get("parent_count") or 0)
    return {
        "synthetic": {
            "fields": synthetic_fields,
            "area_arcmin2": synthetic_fields * FIELD_AREA_ARCMIN2,
            "population_fields": population_fields,
            "population_area_arcmin2": population_fields * FIELD_AREA_ARCMIN2,
            "population_fields_with_training": population_fields_with_training,
            "population_area_arcmin2_with_training": (
                population_fields_with_training * FIELD_AREA_ARCMIN2
            ),
            "record_files": len(records),
            "source_catalogs": len(source_csvs_with_training),
            "input_fingerprint": inputs["synthetic"]["fingerprint"],
            "train_source_catalog": (
                Path(_sky_records_local_dir()) / "sources_train.csv"
            ).is_file(),
        },
        "real": {
            "fields": real_fields,
            "compared_fields": compared_fields,
            "area_arcmin2": real_fields * FIELD_AREA_ARCMIN2,
            "independent_parents": parent_count,
            "available": bool(archive.get("available")),
            "valid": bool(archive.get("valid")),
            "ready": _archive_unavailable_reason(archive) is None,
            "collection_ready": bool(archive.get("ready")),
            "complete": bool(archive.get("complete")),
            "current": bool(archive.get("current")),
            "unavailable_reason": _archive_unavailable_reason(archive),
            "collection_fingerprint": archive.get("collection_fingerprint"),
            "manifest_fingerprint": archive.get("manifest_fingerprint"),
            "source_summary": _archive_source_summary(archive),
        },
        "field_area_arcmin2": FIELD_AREA_ARCMIN2,
        "input_fingerprint": inputs["fingerprint"],
        "comparison_cache": _comparison_cache_state(inputs),
    }


_TFRECORD_COUNTS: dict[tuple, int] = {}


def _count_tfrecord(path: Path) -> int:
    """Count framed TFRecord entries from their length headers, without a
    TensorFlow dataset pass (memoised on the file's stat)."""
    if not path.is_file():
        return 0
    key = fs_stamp.stat_key(path)
    if key in _TFRECORD_COUNTS:
        return _TFRECORD_COUNTS[key]
    count = _count_tfrecord_frames(path)
    if len(_TFRECORD_COUNTS) >= _FIELD_COUNTS_MAX:
        _TFRECORD_COUNTS.clear()
    _TFRECORD_COUNTS[key] = count
    return count


def _count_tfrecord_frames(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        while True:
            length_bytes = handle.read(8)
            if not length_bytes:
                break
            if len(length_bytes) != 8:
                raise ValueError(f"truncated TFRecord length in {path}")
            length = int.from_bytes(length_bytes, "little", signed=False)
            handle.seek(4 + length + 4, os.SEEK_CUR)
            count += 1
    return count


def _synthetic_fields(paths: Iterable[Path]) -> Iterator[np.ndarray]:
    for path in paths:
        for raw in tf.data.TFRecordDataset([str(path)]):
            yield np.asarray(deserialize_image(raw).data, dtype=np.float32)


def _center_crop(array: np.ndarray, size: int) -> np.ndarray:
    y0 = max(0, (array.shape[0] - size) // 2)
    x0 = max(0, (array.shape[1] - size) // 2)
    return array[y0:y0 + size, x0:x0 + size]


def _archive_fields(manifest: dict[str, Any]) -> Iterator[
    tuple[np.ndarray, dict[str, Any]]
]:
    provider = _archive_provider()
    for sample in provider.iter_comparison_fields(manifest):
        metadata = {
            key: getattr(sample, key, None)
            for key in (
                "sample_id",
                "source_sample_id",
                "parent_id",
                "field",
                "ra",
                "dec",
                "source_release",
                "source_plan_fingerprint",
                "position_index",
                "position_name",
                "bundle_sha256",
            )
        }
        if isinstance(sample, dict):
            metadata.update({key: sample.get(key) for key in metadata})
        if metadata["sample_id"] is None or not metadata["parent_id"]:
            raise ValueError(
                "archive field metadata must include sample_id and parent_id"
            )
        yield np.asarray(
            provider.load_field(sample, manifest), dtype=np.float32,
        ), metadata


def _normalise_field(field: np.ndarray) -> np.ndarray:
    data = np.asarray(field, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"expected H×W×4 field, got shape {data.shape}")
    if data.shape[-1] != len(BANDS) and data.shape[0] == len(BANDS):
        data = np.moveaxis(data, 0, -1)
    if data.shape[-1] != len(BANDS):
        raise ValueError(f"expected four bands, got shape {data.shape}")
    return _center_crop(data, ANALYSIS_SIZE)


def _power_geometry(size: int = ANALYSIS_SIZE) -> tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftfreq(size, d=PIXEL_SCALE_ARCSEC)
    fx = np.fft.rfftfreq(size, d=PIXEL_SCALE_ARCSEC)
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    positive = radius[radius > 0]
    edges = np.geomspace(max(1.0 / (size * PIXEL_SCALE_ARCSEC), positive.min()),
                         positive.max(), 25)
    return radius, edges


def _radial_average(values: np.ndarray, radius: np.ndarray,
                    edges: np.ndarray) -> np.ndarray:
    flat_r = radius.reshape(-1)
    flat_v = np.asarray(values).reshape(-1)
    which = np.digitize(flat_r, edges) - 1
    out = np.full(len(edges) - 1, np.nan, dtype=np.float64)
    for index in range(len(out)):
        selected = flat_v[which == index]
        selected = selected[np.isfinite(selected)]
        if selected.size:
            out[index] = float(np.mean(selected))
    return out


class _FieldAccumulator:
    def __init__(self) -> None:
        self.radius, self.k_edges = _power_geometry()
        self.samples: list[list[np.ndarray]] = [[] for _ in BANDS]
        self.power: list[list[np.ndarray]] = [[] for _ in BANDS]
        self.field_means: list[list[float]] = [[] for _ in BANDS]
        self.field_metrics: list[dict[str, list[float]]] = [
            {metric: [] for metric in FIELD_METRICS} for _ in BANDS
        ]
        self.band_correlations: dict[str, list[float]] = {
            f"{BANDS[left]}:{BANDS[right]}": []
            for left in range(len(BANDS))
            for right in range(left + 1, len(BANDS))
        }
        self.band_correlation_parents: dict[str, list[str]] = {
            pair: [] for pair in self.band_correlations
        }
        self.parent_ids: list[str] = []
        self.sample_ids: list[str] = []
        self.count = 0
        self.window = np.outer(np.hanning(ANALYSIS_SIZE),
                               np.hanning(ANALYSIS_SIZE)).astype(np.float32)

    def add(
        self,
        field: np.ndarray,
        *,
        parent_id: str | int | None = None,
        sample_id: str | int | None = None,
    ) -> None:
        data = _normalise_field(field)
        default_id = f"field-{self.count:06d}"
        parent = default_id if parent_id is None else str(parent_id)
        sample = default_id if sample_id is None else str(sample_id)
        if not parent:
            raise ValueError("field parent_id cannot be empty")
        if not sample:
            raise ValueError("field sample_id cannot be empty")
        self.parent_ids.append(parent)
        self.sample_ids.append(sample)
        self.count += 1
        for band in range(len(BANDS)):
            plane = data[..., band]
            values = plane[np.isfinite(plane)]
            if not values.size:
                raise ValueError(f"field has no finite {BANDS[band]} pixels")
            sampled = plane[::8, ::8].reshape(-1)
            sampled = sampled[np.isfinite(sampled)]
            self.samples[band].append(sampled)
            median = float(np.median(values))
            mean = float(np.mean(values))
            metrics = {
                "mean": mean,
                "median": median,
                "std": float(np.std(values)),
                "robust_std": float(
                    1.4826 * np.median(np.abs(values - median))
                ),
                "p01": float(np.percentile(values, 1)),
                "p99": float(np.percentile(values, 99)),
                "zero_fraction": float(np.mean(values == 0)),
                "negative_fraction": float(np.mean(values < 0)),
            }
            for metric, value in metrics.items():
                self.field_metrics[band][metric].append(value)
            self.field_means[band].append(mean)
            filled = np.where(np.isfinite(plane), plane, median)
            centered = (filled - mean) * self.window
            fft = np.fft.rfft2(centered)
            self.power[band].append(
                _radial_average(np.abs(fft) ** 2, self.radius, self.k_edges)
            )
        sampled_bands = data[::4, ::4, :].reshape(-1, len(BANDS))
        for left in range(len(BANDS)):
            for right in range(left + 1, len(BANDS)):
                pair = sampled_bands[:, [left, right]]
                pair = pair[np.all(np.isfinite(pair), axis=1)]
                if pair.shape[0] < 3:
                    continue
                if np.std(pair[:, 0]) == 0 or np.std(pair[:, 1]) == 0:
                    continue
                value = float(np.corrcoef(pair[:, 0], pair[:, 1])[0, 1])
                if np.isfinite(value):
                    key = f"{BANDS[left]}:{BANDS[right]}"
                    self.band_correlations[key].append(value)
                    self.band_correlation_parents[key].append(parent)

    @property
    def independent_parent_count(self) -> int:
        return len(set(self.parent_ids))

    @property
    def parent_sample_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for parent_id in self.parent_ids:
            counts[parent_id] = counts.get(parent_id, 0) + 1
        return counts


def _json_curve(values: np.ndarray) -> list[float | None]:
    return [float(value) if np.isfinite(value) else None
            for value in np.asarray(values).reshape(-1)]


def _parent_groups(parent_ids: Sequence[str]) -> list[np.ndarray]:
    grouped: dict[str, list[int]] = {}
    for index, parent_id in enumerate(parent_ids):
        grouped.setdefault(str(parent_id), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in grouped.values()]


def _cluster_bootstrap_indices(
    parent_ids: Sequence[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample parents while retaining every field within each selected parent."""
    groups = _parent_groups(parent_ids)
    if not groups:
        raise ValueError("cannot bootstrap an empty parent collection")
    selected = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[index] for index in selected])


def _grouped_curve_summary(
    rows: list[np.ndarray],
    parent_ids: Sequence[str],
    *,
    seed: int,
) -> dict[str, Any]:
    stacked = np.stack(rows)
    if len(stacked) != len(parent_ids):
        raise ValueError("row and parent-id counts differ")
    rng = np.random.default_rng(seed)
    boot = np.full((SCALE_BOOTSTRAPS, stacked.shape[1]), np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p16 = np.nanpercentile(stacked, 16, axis=0)
        median = np.nanmedian(stacked, axis=0)
        p84 = np.nanpercentile(stacked, 84, axis=0)
        for index in range(SCALE_BOOTSTRAPS):
            selected = _cluster_bootstrap_indices(parent_ids, rng)
            boot[index] = np.nanmedian(stacked[selected], axis=0)
        median_p16 = np.nanpercentile(boot, 16, axis=0)
        median_p84 = np.nanpercentile(boot, 84, axis=0)
    return {
        "p16": _json_curve(p16),
        "median": _json_curve(median),
        "p84": _json_curve(p84),
        "median_ci": {
            "p16": _json_curve(median_p16),
            "p84": _json_curve(median_p84),
        },
        "independent_parents": len(_parent_groups(parent_ids)),
        "interval": "field-to-field 16–84% range",
        "median_uncertainty": "16–84% parent-cluster bootstrap interval",
    }


def _grouped_scalar_interval(
    values: Sequence[float],
    parent_ids: Sequence[str],
    *,
    seed: int,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) != len(parent_ids):
        raise ValueError("value and parent-id counts differ")
    rng = np.random.default_rng(seed)
    boot = np.full(SCALE_BOOTSTRAPS, np.nan)
    for index in range(SCALE_BOOTSTRAPS):
        selected = _cluster_bootstrap_indices(parent_ids, rng)
        boot[index] = float(np.nanmedian(array[selected]))
    return {
        "median": float(np.nanmedian(array)),
        "p16": float(np.nanpercentile(array, 16)),
        "p84": float(np.nanpercentile(array, 84)),
        "median_ci": {
            "p16": float(np.nanpercentile(boot, 16)),
            "p84": float(np.nanpercentile(boot, 84)),
        },
    }


def _normalise_scale_curve(values: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Return a unit-integral 2-D variance density over logarithmic k."""
    curve = np.asarray(values, dtype=np.float64)
    variance_density = k**2 * curve
    valid = np.isfinite(variance_density) & (variance_density >= 0) & (k > 0)
    out = np.full_like(variance_density, np.nan)
    if np.count_nonzero(valid) < 2:
        return out
    integral = float(np.trapezoid(variance_density[valid], np.log(k[valid])))
    if not np.isfinite(integral) or integral <= 0:
        return out
    out[valid] = variance_density[valid] / integral
    return out


def _scale_similarity(
    synthetic_rows: list[np.ndarray],
    real_rows: list[np.ndarray],
    k: np.ndarray,
    *,
    seed: int,
    synthetic_parents: Sequence[str] | None = None,
    real_parents: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare scale allocation using independent parents as sample units."""
    if synthetic_parents is None:
        synthetic_parents = [f"synthetic-{index}" for index in range(
            len(synthetic_rows)
        )]
    if real_parents is None:
        real_parents = [f"real-{index}" for index in range(len(real_rows))]
    synthetic = np.stack(synthetic_rows)
    real = np.stack(real_rows)
    if len(synthetic) != len(synthetic_parents):
        raise ValueError("synthetic row and parent-id counts differ")
    if len(real) != len(real_parents):
        raise ValueError("real row and parent-id counts differ")
    synthetic_parent_count = len(_parent_groups(synthetic_parents))
    real_parent_count = len(_parent_groups(real_parents))
    synthetic_shapes = np.stack([
        _normalise_scale_curve(row, k) for row in synthetic
    ])
    real_shapes = np.stack([
        _normalise_scale_curve(row, k) for row in real
    ])

    def representative(rows: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(rows, axis=0)
        return _normalise_scale_curve(median / k**2, k)

    def total_variance(row: np.ndarray) -> float:
        density = k**2 * row
        valid = np.isfinite(density) & (density >= 0) & (k > 0)
        if np.count_nonzero(valid) < 2:
            return math.nan
        return float(np.trapezoid(density[valid], np.log(k[valid])))

    synthetic_total = np.asarray(
        [total_variance(row) for row in synthetic], dtype=np.float64
    )
    real_total = np.asarray(
        [total_variance(row) for row in real], dtype=np.float64
    )

    def compare(
        synthetic_shape: np.ndarray,
        real_shape: np.ndarray,
        synthetic_variance: float,
        real_variance: float,
    ) -> tuple[np.ndarray, float, float]:
        valid = (
            np.isfinite(synthetic_shape)
            & np.isfinite(real_shape)
            & (synthetic_shape > 0)
            & (real_shape > 0)
        )
        ratio = np.full_like(k, np.nan)
        ratio[valid] = np.log10(
            synthetic_shape[valid] / real_shape[valid]
        )
        overlap = (
            float(np.trapezoid(
                np.sqrt(synthetic_shape[valid] * real_shape[valid]),
                np.log(k[valid]),
            ))
            if np.count_nonzero(valid) >= 2 else math.nan
        )
        variance_ratio = (
            synthetic_variance / real_variance
            if np.isfinite(synthetic_variance)
            and np.isfinite(real_variance)
            and real_variance > 0 else math.nan
        )
        return ratio, float(np.clip(overlap, 0.0, 1.0)), variance_ratio

    synthetic_shape = representative(synthetic_shapes)
    real_shape = representative(real_shapes)
    ratio, overlap, variance_ratio = compare(
        synthetic_shape,
        real_shape,
        float(np.nanmedian(synthetic_total)),
        float(np.nanmedian(real_total)),
    )

    rng = np.random.default_rng(seed)
    ratio_boot = np.full((SCALE_BOOTSTRAPS, len(k)), np.nan)
    overlap_boot = np.full(SCALE_BOOTSTRAPS, np.nan)
    variance_boot = np.full(SCALE_BOOTSTRAPS, np.nan)
    for index in range(SCALE_BOOTSTRAPS):
        synthetic_indices = _cluster_bootstrap_indices(
            synthetic_parents, rng,
        )
        real_indices = _cluster_bootstrap_indices(real_parents, rng)
        boot_ratio, boot_overlap, boot_variance = compare(
            representative(synthetic_shapes[synthetic_indices]),
            representative(real_shapes[real_indices]),
            float(np.nanmedian(synthetic_total[synthetic_indices])),
            float(np.nanmedian(real_total[real_indices])),
        )
        ratio_boot[index] = boot_ratio
        overlap_boot[index] = boot_overlap
        variance_boot[index] = boot_variance

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratio_p16 = np.nanpercentile(ratio_boot, 16, axis=0)
        ratio_p84 = np.nanpercentile(ratio_boot, 84, axis=0)
    return {
        "k": k.tolist(),
        "log_shape_ratio": {
            "median": _json_curve(ratio),
            "p16": _json_curve(ratio_p16),
            "p84": _json_curve(ratio_p84),
        },
        "overlap": {
            "median": overlap,
            "p16": float(np.nanpercentile(overlap_boot, 16)),
            "p84": float(np.nanpercentile(overlap_boot, 84)),
        },
        "variance_ratio": {
            "median": variance_ratio,
            "p16": float(np.nanpercentile(variance_boot, 16)),
            "p84": float(np.nanpercentile(variance_boot, 84)),
        },
        "bootstrap": {
            "draws": SCALE_BOOTSTRAPS,
            "unit": "parent cluster",
            "synthetic_parents": synthetic_parent_count,
            "real_parents": real_parent_count,
        },
        "x_label": "angular frequency (cycles / arcsec)",
        "y_label": "log₁₀ synthetic / real normalized scale power",
    }


def _field_payload(synthetic: _FieldAccumulator,
                   real: _FieldAccumulator) -> dict[str, Any]:
    centers_k = np.sqrt(synthetic.k_edges[:-1] * synthetic.k_edges[1:])
    histograms: dict[str, Any] = {}
    power: dict[str, Any] = {}
    scale_similarity: dict[str, Any] = {}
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
            "synthetic": _grouped_curve_summary(
                synthetic.power[band_index],
                synthetic.parent_ids,
                seed=2100 + band_index,
            ),
            "real": _grouped_curve_summary(
                real.power[band_index],
                real.parent_ids,
                seed=2200 + band_index,
            ),
            "x_label": "angular frequency (cycles / arcsec)",
            "y_label": "mean-subtracted power (e⁻²)",
        }
        scale_similarity[band] = _scale_similarity(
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
        acc: _FieldAccumulator,
        *,
        seed: int,
    ) -> dict[str, Any]:
        return {
            band: {
                metric: _grouped_scalar_interval(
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
        _grouped_scalar_interval(
            synthetic.band_correlations[pair],
            synthetic.band_correlation_parents[pair],
            seed=4100 + pair_index,
        )
        for pair_index, pair in enumerate(correlation_pairs)
    ]
    real_correlation_intervals = [
        _grouped_scalar_interval(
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
        "scale_similarity": scale_similarity,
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


def _finite(value: Any) -> float | None:
    if np.ma.is_masked(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


#: Distinct ``field_index`` count of one source CSV, keyed on its stat (the
#: CSVs are re-read by every realism request otherwise: ~0.24 s).
_FIELD_COUNTS: dict[tuple, int] = {}
_FIELD_COUNTS_MAX = 64


def _file_field_count(path: Path) -> int:
    key = fs_stamp.stat_key(path)
    count = _FIELD_COUNTS.get(key)
    if count is None:
        fields: set[int] = set()
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                fields.add(int(raw["field_index"]))
        count = len(fields)
        if len(_FIELD_COUNTS) >= _FIELD_COUNTS_MAX:
            _FIELD_COUNTS.clear()
        _FIELD_COUNTS[key] = count
    return count


def _source_field_count(paths: Iterable[Path]) -> int:
    return sum(_file_field_count(Path(path)) for path in paths)


def _derive_colours(row: dict[str, Any]) -> None:
    for colour, left, right in (
        ("vis_y_color", "mag_vis", "mag_y_e"),
        ("y_j_color", "mag_y_e", "mag_j_e"),
        ("j_h_color", "mag_j_e", "mag_h_e"),
    ):
        if row.get(colour) is not None:
            continue
        left_value = _finite(row.get(left))
        right_value = _finite(row.get(right))
        if left_value is not None and right_value is not None:
            row[colour] = left_value - right_value


def _read_synthetic_sources(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    for path in paths:
        local_max = -1
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                field_index = int(raw["field_index"]) + offset
                local_max = max(local_max, int(raw["field_index"]))
                if source_is_off_field(raw):
                    continue
                source_type = str(raw.get("type", "unknown")).strip().lower()
                row: dict[str, Any] = {
                    # Lensed galaxies are part of the galaxy population here:
                    # there are too few synthetic lenses for a meaningful
                    # standalone distribution and MER has no matching lens
                    # classification.
                    "type": "galaxy" if source_type == "lens" else source_type,
                    "render": str(raw.get("render", "")).strip().lower(),
                    "field_index": field_index,
                    "population_prior": str(
                        raw.get("population_prior", "")
                    ).strip(),
                    "morphology_activity_class": str(
                        raw.get("morphology_activity_class", "")
                    ).strip(),
                }
                for key in _PARAM_META:
                    if key == "objects_per_field":
                        continue
                    row[key] = _finite(raw.get(key))
                for key in (
                    "galaxy_density_arcmin2",
                    "tng_density_arcmin2",
                    "tng_mf_alpha",
                ):
                    row[key] = _finite(raw.get(key))
                for band, flux_key, magnitude_key in (
                    ("VIS", "flux_vis_e", "mag_vis"),
                    ("Y_E", "flux_y_e", "mag_y_e"),
                    ("J_E", "flux_j_e", "mag_j_e"),
                    ("H_E", "flux_h_e", "mag_h_e"),
                ):
                    if row.get(magnitude_key) is None and row.get(flux_key):
                        row[magnitude_key] = _finite(electrons_to_ab_mag(
                            row[flux_key], Config.get_band(band)
                        ))
                _derive_colours(row)
                rows.append(row)
        offset += local_max + 1
    return rows


def _synthetic_dataset_tng_prior(rows: list[dict[str, Any]]) -> float:
    """Raw TNG budget that produced the displayed source truth.

    New source catalogs persist the value per TNG row. Existing cached
    catalogs predate that column and are known to use the legacy 60/arcmin²
    generator; never reinterpret those pixels with the live Config value.
    """
    saved = [
        value
        for row in rows
        if str(row.get("render")) == "tng"
        if (
            value := _finite(
                row.get("galaxy_density_arcmin2")
                or row.get("tng_density_arcmin2")
            )
        ) is not None
    ]
    if saved:
        return float(np.median(saved))
    return float(Config.TNG_LEGACY_DATASET_DENSITY_ARCMIN2)


def _read_euclid_sources() -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    path = euclid_catalog_path()
    meta = _read_json(euclid_catalog_meta_path())
    if (
        not path.is_file()
        or meta is None
        or meta.get("catalog_version") != CATALOG_VERSION
    ):
        return [], None
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {"type": raw.get("type", "unknown")}
            for key in _PARAM_META:
                if key != "objects_per_field":
                    row[key] = _finite(raw.get(key))
            _derive_colours(row)
            rows.append(row)
    return rows, meta


def _histogram(values: Sequence[float]) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return {"x": [], "density": [], "count": 0}
    lo, hi = np.percentile(data, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(data.min()) - 0.5, float(data.max()) + 0.5
    bins = min(36, max(8, int(np.sqrt(data.size))))
    edges = np.linspace(float(lo), float(hi), bins + 1)
    clipped = data[(data >= lo) & (data <= hi)]
    counts, _ = np.histogram(clipped, bins=edges)
    density = counts / max(int(counts.sum()), 1)
    return {
        "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "density": density.tolist(),
        "count": int(data.size),
        "range": [float(lo), float(hi)],
    }


def _parameter_payload(rows: list[dict[str, Any]], area_arcmin2: float,
                       *, include_per_field: bool) -> dict[str, Any]:
    types = sorted({str(row.get("type", "unknown")) for row in rows})
    parameters: dict[str, Any] = {}
    for parameter, (label, unit) in _PARAM_META.items():
        series: dict[str, Any] = {}
        if parameter == "objects_per_field":
            if not include_per_field:
                continue
            field_ids = sorted({int(row["field_index"]) for row in rows})
            counts_by_type = {
                kind: dict.fromkeys(field_ids, 0)
                for kind in types
            }
            for row in rows:
                kind = str(row.get("type", "unknown"))
                counts_by_type[kind][int(row["field_index"])] += 1
            for kind in types:
                counts = [counts_by_type[kind][field_id]
                          for field_id in field_ids]
                series[kind] = _histogram(counts)
        else:
            for kind in types:
                values = [
                    value for row in rows if row.get("type") == kind
                    if (value := _finite(row.get(parameter))) is not None
                ]
                if values:
                    series[kind] = _histogram(values)
        if series:
            parameters[parameter] = {
                "label": label,
                "unit": unit,
                "series": series,
            }
    counts = {kind: sum(row.get("type") == kind for row in rows) for kind in types}
    return {
        "objects": len(rows),
        "counts": counts,
        "density_arcmin2": {
            kind: count / area_arcmin2 if area_arcmin2 > 0 else None
            for kind, count in counts.items()
        },
        "area_arcmin2": area_arcmin2,
        "parameters": parameters,
    }


def _shared_histogram(
    values: list[float],
    edges: np.ndarray,
    area_arcmin2: float,
) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    counts, _ = np.histogram(data, bins=edges)
    return {
        "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "density": (
            counts / area_arcmin2
            if area_arcmin2 > 0 else np.zeros_like(counts, dtype=float)
        ).tolist(),
        "count": int(data.size),
        "range": [float(edges[0]), float(edges[-1])],
    }


def _shared_parameter_payload(
    synthetic_rows: list[dict[str, Any]],
    euclid_rows: list[dict[str, Any]],
    synthetic_area_arcmin2: float,
    euclid_area_arcmin2: float,
) -> dict[str, Any]:
    """Build only like-for-like observables on identical histogram bins."""

    def comparison_class(row: dict[str, Any], *, euclid: bool) -> str | None:
        kind = str(row.get("type", "unknown"))
        if kind == "star":
            return "star"
        if kind == "galaxy" or (euclid and kind == "unknown"):
            return "nonstellar"
        return None

    parameters: dict[str, Any] = {}
    for parameter, (label, unit) in _SHARED_PARAMETERS.items():
        values_by_class: dict[str, tuple[list[float], list[float]]] = {}
        for kind in ("nonstellar", "star"):
            synthetic_values = [
                value for row in synthetic_rows
                if comparison_class(row, euclid=False) == kind
                if (value := _finite(row.get(parameter))) is not None
            ]
            euclid_values = [
                value for row in euclid_rows
                if comparison_class(row, euclid=True) == kind
                if (value := _finite(row.get(parameter))) is not None
            ]
            if not synthetic_values or not euclid_values:
                continue
            values_by_class[kind] = (synthetic_values, euclid_values)
        if values_by_class:
            combined = np.asarray([
                value
                for pair in values_by_class.values()
                for values in pair
                for value in values
            ], dtype=np.float64)
            lo, hi = float(combined.min()), float(combined.max())
            if hi <= lo:
                lo, hi = lo - 0.5, hi + 0.5
            bins = min(36, max(8, int(np.sqrt(combined.size))))
            edges = np.linspace(float(lo), float(hi), bins + 1)
            classes = {
                kind: {
                    "synthetic": _shared_histogram(
                        synthetic_values, edges, synthetic_area_arcmin2
                    ),
                    "euclid": _shared_histogram(
                        euclid_values, edges, euclid_area_arcmin2
                    ),
                }
                for kind, (synthetic_values, euclid_values)
                in values_by_class.items()
            }
            parameters[parameter] = {
                "label": label,
                "unit": unit,
                "classes": classes,
            }
    return {
        "parameters": parameters,
        "class_labels": {
            "nonstellar": "galaxies / non-stellar candidates",
            "star": "stars",
        },
        "density_unit": "objects / arcmin² / bin",
    }


def _phz_probability_relation(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Compact MER-galaxy versus PHZ-galaxy classification diagnostic."""
    pairs = [
        (1.0 - point, phz)
        for row in rows
        if (point := _finite(row.get("point_like_prob"))) is not None
        if (phz := _finite(row.get("phz_gal_prob"))) is not None
        if 0.0 <= point <= 1.0 and 0.0 <= phz <= 1.0
    ]
    if not pairs:
        return None
    values = np.asarray(pairs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, 11)
    index = np.clip(np.digitize(values[:, 0], edges) - 1, 0, 9)
    counts = np.bincount(index, minlength=10)
    summed = np.bincount(index, weights=values[:, 1], minlength=10)
    mean = np.divide(
        summed, counts, out=np.full(10, np.nan), where=counts > 0,
    )
    correlation = (
        float(np.corrcoef(values[:, 0], values[:, 1])[0, 1])
        if values.shape[0] > 2
        and np.std(values[:, 0]) > 0.0 and np.std(values[:, 1]) > 0.0
        else None
    )
    return {
        "mer_galaxy_probability": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "mean_phz_galaxy_probability": _json_curve(mean),
        "objects": counts.astype(int).tolist(),
        "correlation": correlation,
        "interpretation": (
            "MER uses 1-POINT_LIKE_PROB; PHZ_GAL_PROB is shown only as a "
            "classification diagnostic and does not renormalize density"
        ),
    }


def _tng_colour_conditioning_payload(
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Compare rendered TNG colours before and after PHZ conditioning."""
    groups = {
        "current": [
            row for row in rows
            if row.get("render") == "tng"
            and row.get("population_prior") != "joint_analytical_phz_v2"
        ],
        "phz_conditioned": [
            row for row in rows
            if row.get("render") == "tng"
            and row.get("population_prior") == "joint_analytical_phz_v2"
        ],
    }
    result: dict[str, Any] = {}
    for key, label in (
        ("vis_y_color", "VIS - Y"),
        ("y_j_color", "Y - J"),
        ("j_h_color", "J - H"),
    ):
        values = {
            group: [
                value for row in selected
                if (value := _finite(row.get(key))) is not None
            ]
            for group, selected in groups.items()
        }
        combined = np.asarray([
            value for group_values in values.values() for value in group_values
        ], dtype=np.float64)
        if not combined.size:
            continue
        low, high = np.percentile(combined, [0.5, 99.5])
        if high <= low:
            low, high = float(low) - 0.5, float(high) + 0.5
        edges = np.linspace(float(low), float(high), 31)
        series = {}
        for group, group_values in values.items():
            counts, _ = np.histogram(group_values, bins=edges)
            series[group] = {
                "probability": (
                    counts / counts.sum() if counts.sum() else counts.astype(float)
                ).tolist(),
                "count": len(group_values),
            }
        result[key] = {
            "label": label,
            "x": (0.5 * (edges[:-1] + edges[1:])).tolist(),
            "series": series,
        }
    return {
        "colours": result,
        "available": bool(
            result and all(groups[group] for group in groups)
        ),
        "note": (
            "The PHZ-conditioned curve appears after generating v2 fields; "
            "PHZ never supplies rendered colours"
        ),
    } if result else None


def _population_payload(
    source_csvs: Iterable[Path], synthetic_field_count: int,
) -> dict[str, Any]:
    paths = list(source_csvs)
    synthetic_rows = _read_synthetic_sources(paths)
    population_fields = _source_field_count(paths) or synthetic_field_count
    synthetic_area = population_fields * FIELD_AREA_ARCMIN2
    return {
        "synthetic": _parameter_payload(
            synthetic_rows, synthetic_area, include_per_field=True
        ),
        "synthetic_field_count": population_fields,
    }


def _population_variants(
    synthetic_field_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Test/validation source census and optional training-inclusive view.

    The training toggle changes only generated-source histograms and counts.
    Survey population fitting is owned by the dedicated distribution pages.
    """
    _, current_paths = _synthetic_paths()
    _, all_paths = _synthetic_paths(include_training=True)
    current = _population_payload(current_paths, synthetic_field_count)
    current["synthetic_splits"] = ["test", "validate"]
    current["training_included"] = False

    if all_paths == current_paths:
        with_training = dict(current)
        with_training["training_included"] = False
        return current, with_training

    with_training = _population_payload(all_paths, synthetic_field_count)
    with_training["synthetic_splits"] = ["train", "test", "validate"]
    with_training["training_included"] = True
    return current, with_training


def refresh_population_comparison() -> dict[str, Any] | None:
    """Refresh source-population statistics without rereading image fields."""
    payload = read_comparison()
    if payload is None:
        return None
    previous_inputs = payload.get("provenance", {}).get("inputs")
    current_inputs = _comparison_input_state()
    if isinstance(previous_inputs, dict):
        previous_synthetic = previous_inputs.get("synthetic", {})
        current_synthetic = current_inputs.get("synthetic", {})
        field_identity_unchanged = (
            previous_inputs.get("archive", {}).get("collection_fingerprint")
            == current_inputs.get("archive", {}).get("collection_fingerprint")
            and previous_synthetic.get("records") == current_synthetic.get("records")
            and previous_synthetic.get("current_sources")
            == current_synthetic.get("current_sources")
        )
        if not field_identity_unchanged:
            raise RuntimeError(
                "image fields or current source catalogs changed; rebuild the full "
                "population comparison"
            )
    synthetic_field_count = int(
        payload.get("samples", {}).get("synthetic", {}).get("fields", 0)
    )
    population, population_with_training = _population_variants(
        synthetic_field_count,
    )
    payload["population"] = population
    payload["population_with_training"] = population_with_training
    provenance = dict(payload.get("provenance") or {})
    provenance.update({
        "input_fingerprint": current_inputs["fingerprint"],
        "inputs": current_inputs,
        "population_refreshed_at": datetime.now(UTC).isoformat(),
    })
    payload["provenance"] = provenance
    _write_json(comparison_path(), payload)
    return population


def build_comparison(
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    records, _ = _synthetic_paths()
    archive_state = _archive_collection_state()
    synthetic_count = sum(_count_tfrecord(path) for path in records)
    if not records:
        raise FileNotFoundError("no local dirty test/validate TFRecords")
    unavailable = _archive_unavailable_reason(archive_state)
    if unavailable is not None:
        raise FileNotFoundError(
            f"multipoint Euclid archive collection unavailable: {unavailable}"
        )
    if not archive_state.get("collection_fingerprint"):
        raise FileNotFoundError(
            "multipoint Euclid archive collection has no collection fingerprint"
        )
    real_count = int(archive_state.get("sample_count") or 0)
    if real_count <= 0:
        raise FileNotFoundError(
            "multipoint Euclid archive collection has no completed samples"
        )
    provider = _archive_provider()
    manifest = provider.load_manifest()
    inputs_before = _comparison_input_state(archive_state)

    total = synthetic_count + real_count
    done = 0
    synthetic_acc = _FieldAccumulator()
    synthetic_detection = DetectionAccumulator()
    for record_path in records:
        source_path = record_path.with_name(
            record_path.name
            .replace("dirty_", "sources_")
            .replace(".tfrecord", ".csv")
        )
        truth_by_field = read_sources(str(source_path))
        for field_index, field in enumerate(_synthetic_fields([record_path])):
            normalized = _normalise_field(field)
            synthetic_id = f"{record_path.stem}:{field_index}"
            synthetic_acc.add(
                normalized,
                parent_id=synthetic_id,
                sample_id=synthetic_id,
            )
            synthetic_detection.add(
                normalized[..., 0],
                truth_by_field.get(field_index, []),
            )
            done += 1
            if progress:
                progress(done, total, "synthetic LR fields + VIS detections")

    real_acc = _FieldAccumulator()
    real_detection = DetectionAccumulator()
    real_sample_metadata: list[dict[str, Any]] = []
    for field, metadata in _archive_fields(manifest):
        normalized = _normalise_field(field)
        real_acc.add(
            normalized,
            parent_id=metadata["parent_id"],
            sample_id=metadata["sample_id"],
        )
        real_detection.add(normalized[..., 0])
        real_sample_metadata.append(metadata)
        done += 1
        if progress:
            progress(done, total, "multipoint Euclid LR fields + VIS detections")
    if real_acc.count != real_count:
        raise RuntimeError(
            "multipoint archive yielded "
            f"{real_acc.count} samples; manifest reports {real_count}"
        )

    detections = detection_payload(synthetic_detection, real_detection)
    fields = _field_payload(synthetic_acc, real_acc)
    fields["source_detection"] = detections

    population, population_with_training = _population_variants(
        synthetic_acc.count,
    )
    inputs_after = _comparison_input_state()
    if inputs_after["fingerprint"] != inputs_before["fingerprint"]:
        raise RuntimeError(
            "comparison inputs changed while statistics were being built; retry"
        )
    payload = {
        "version": VERSION,
        "provenance": {
            "generated_at": datetime.now(UTC).isoformat(),
            "input_fingerprint": inputs_before["fingerprint"],
            "inputs": inputs_before,
        },
        "geometry": {
            "tile_size": TILE_SIZE,
            "analysis_size": ANALYSIS_SIZE,
            "pixel_scale_arcsec": PIXEL_SCALE_ARCSEC,
            "field_area_arcmin2": FIELD_AREA_ARCMIN2,
        },
        "samples": {
            "synthetic": {
                "fields": synthetic_acc.count,
                "area_arcmin2": synthetic_acc.count * FIELD_AREA_ARCMIN2,
                "splits": ["test", "validate"],
                "independent_parents": synthetic_acc.independent_parent_count,
            },
            "real": {
                "fields": real_acc.count,
                "area_arcmin2": real_acc.count * FIELD_AREA_ARCMIN2,
                "independent_parents": real_acc.independent_parent_count,
                "parent_ids": sorted(real_acc.parent_sample_counts),
                "parent_sample_counts": real_acc.parent_sample_counts,
                "archive_collection_fingerprint": archive_state[
                    "collection_fingerprint"
                ],
                "archive_manifest_fingerprint": archive_state.get(
                    "manifest_fingerprint"
                ),
                "source_summary": _archive_source_summary(archive_state),
                "samples": real_sample_metadata,
            },
        },
        "fields": fields,
        "population": population,
        "population_with_training": population_with_training,
    }
    _write_json(comparison_path(), payload)
    return payload


def query_euclid_population(
    ra: float,
    dec: float,
    radius_arcmin: float,
    *,
    limit: int = MAX_CATALOG_ROWS,
    relogin: Callable[[], bool] | None = None,
    _catalog_path: Path | None = None,
    _meta_path: Path | None = None,
    _phz_pdf_path: Path | None = None,
    _require_nonstellar: bool = True,
) -> dict[str, Any]:
    """Query clean MER+PHZ sources and cache generation-facing columns.

    MER's point-like probability is retained as a fractional membership value;
    hard flags remain available for provenance and single-cone summaries.
    """
    radius_deg = radius_arcmin / 60.0
    release = active_release()
    aperture_columns = ",\n        ".join(
        f"mer.flux_{band}_{multiple}fwhm_aper, "
        f"mer.fluxerr_{band}_{multiple}fwhm_aper"
        for band in APERTURE_BANDS
        for multiple in APERTURE_FWHM_MULTIPLES
    )
    mer_study_columns = ",\n        ".join(
        f"mer.{archive_name} AS {cache_name}"
        for cache_name, archive_name in EUCLID_MER_STUDY_COLUMNS.items()
    )
    morphology_study_columns = ",\n        ".join(
        f"morph.{archive_name} AS {cache_name}"
        for cache_name, archive_name in EUCLID_MORPHOLOGY_STUDY_COLUMNS.items()
    )
    select_sql = f"""
        mer.object_id, mer.right_ascension, mer.declination,
        mer.point_like_prob, mer.extended_prob,
        mer.spurious_prob, mer.blended_prob,
        mer.segmentation_area, mer.semimajor_axis, mer.ellipticity,
        mer.kron_radius, mer.fwhm, mer.mu_max, mer.mumax_minus_mag,
        mer.gal_ebv, mer.gaia_id, mer.gaia_match_quality,
        mer.flux_vis_psf, mer.fluxerr_vis_psf,
        {aperture_columns},
        mer.flux_detection_total, mer.fluxerr_detection_total,
        mer.flux_vis_sersic, mer.fluxerr_vis_sersic,
        mer.vis_det, mer.det_quality_flag,
        {mer_study_columns},
        {morphology_study_columns},
        cls.phz_star_prob, cls.phz_gal_prob, cls.phz_qso_prob,
        cls.phz_classification,
        pz.phz_pdf, pz.phz_median, pz.phz_mode_1, pz.phz_mode_1_area,
        pz.phz_mode_2, pz.phz_mode_2_area, pz.phz_flags,
        phys.phys_param_flags AS phz_phys_flags,
        phys.quality_flag AS phz_phys_quality_flag,
        phys.phz_pp_median_redshift,
        phys.phz_pp_68_redshift,
        phys.phz_pp_median_stellarmass,
        phys.phz_pp_68_stellarmass,
        phys.phz_pp_median_sfr,
        phys.phz_pp_68_sfr,
        phys.phz_pp_median_sfhage,
        phys.phz_pp_68_sfhage,
        phys.phz_pp_median_mu,
        phys.phz_pp_68_mu,
        phys.phz_pp_median_mv,
        phys.phz_pp_68_mv,
        phys.phz_pp_median_mj,
        phys.phz_pp_68_mj,
        phys.phz_pp_median_mvis,
        phys.phz_pp_68_mvis"""
    where_sql = f"""CONTAINS(
        POINT('ICRS', mer.right_ascension, mer.declination),
        CIRCLE('ICRS', {float(ra)}, {float(dec)}, {radius_deg})
    ) = 1
      AND mer.det_quality_flag = 0
      AND mer.flag_vis = 0
      AND (mer.spurious_flag IS NULL OR mer.spurious_flag = 0)
      AND mer.flux_vis_psf IS NOT NULL
      AND mer.flux_vis_psf > 0
    """
    query = f"""
    SELECT TOP {int(limit)}
        {select_sql}
    FROM {release.table('mer')} AS mer
    LEFT OUTER JOIN {release.table('morph')} AS morph
      ON mer.object_id = morph.object_id
    LEFT OUTER JOIN {release.table('phz_class')} AS cls
      ON mer.object_id = cls.object_id
    LEFT OUTER JOIN {release.table('photo_z')} AS pz
      ON mer.object_id = pz.object_id
    LEFT OUTER JOIN {release.table('phys')} AS phys
      ON mer.object_id = phys.object_id
    WHERE {where_sql}"""
    if release.split_outer_joins:
        results = _outer_join_in_parts(
            release, select_sql, where_sql, int(limit), relogin,
        )
    else:
        results = _launch_population_query(query, relogin)
    rows: list[dict[str, Any]] = []
    pdf_object_ids: list[str] = []
    pdf_probability: list[np.ndarray] = []

    def value(raw: Any, key: str) -> float | None:
        try:
            return _finite(raw[key])
        except (KeyError, IndexError, TypeError):
            return None

    def magnitude(flux: float | None) -> float | None:
        return float(uJy_to_ab_mag(flux)) if flux is not None and flux > 0 else None

    def signal_to_noise(flux: float | None,
                        error: float | None) -> float | None:
        return (
            flux / error
            if flux is not None and error is not None and error > 0 else None
        )

    def interval(raw: Any, key: str) -> tuple[float | None, float | None]:
        values = _result_vector(raw, key, 2)
        if values is None:
            return None, None
        return float(values[0]), float(values[1])

    for raw in ([] if results is None else results):
        flux = value(raw, "flux_vis_psf")
        flux_error = value(raw, "fluxerr_vis_psf")
        if flux is None or flux <= 0:
            continue
        point_like = value(raw, "point_like_flag")
        extended = value(raw, "extended_flag")
        source_type = (
            "star" if point_like == 1
            else "galaxy" if extended == 1
            else "unknown"
        )
        aperture_fluxes = {
            (band, multiple): value(
                raw, f"flux_{band}_{multiple}fwhm_aper",
            )
            for band in APERTURE_BANDS
            for multiple in APERTURE_FWHM_MULTIPLES
        }
        aperture_errors = {
            (band, multiple): value(
                raw, f"fluxerr_{band}_{multiple}fwhm_aper",
            )
            for band in APERTURE_BANDS
            for multiple in APERTURE_FWHM_MULTIPLES
        }
        magnitudes = {
            band: magnitude(aperture_fluxes[band, 3])
            for band in APERTURE_BANDS
        }
        try:
            gaia_text = str(raw["gaia_id"]).strip()
        except (KeyError, IndexError, TypeError):
            gaia_text = ""
        gaia_id = gaia_text if gaia_text and gaia_text not in {"--", "nan"} else None
        object_id = str(raw["object_id"])
        rebinned_pdf, retained_pdf_mass = _rebin_phz_pdf(
            _result_vector(raw, "phz_pdf", PHZ_PDF_GRID.size)
        )
        if rebinned_pdf is not None:
            pdf_object_ids.append(object_id)
            pdf_probability.append(rebinned_pdf)
        redshift_interval = interval(raw, "phz_pp_68_redshift")
        mass_interval = interval(raw, "phz_pp_68_stellarmass")
        sfr_interval = interval(raw, "phz_pp_68_sfr")
        age_interval = interval(raw, "phz_pp_68_sfhage")
        u_interval = interval(raw, "phz_pp_68_mu")
        v_interval = interval(raw, "phz_pp_68_mv")
        j_interval = interval(raw, "phz_pp_68_mj")
        vis_interval = interval(raw, "phz_pp_68_mvis")
        rows.append({
            "object_id": object_id,
            "gaia_id": gaia_id,
            "type": source_type,
            "ra": value(raw, "right_ascension"),
            "dec": value(raw, "declination"),
            "mag_vis": magnitudes["vis"],
            "mag_y_e": magnitudes["y"],
            "mag_j_e": magnitudes["j"],
            "mag_h_e": magnitudes["h"],
            "vis_y_color": (
                magnitudes["vis"] - magnitudes["y"]
                if magnitudes["vis"] is not None and magnitudes["y"] is not None
                else None
            ),
            "y_j_color": (
                magnitudes["y"] - magnitudes["j"]
                if magnitudes["y"] is not None and magnitudes["j"] is not None
                else None
            ),
            "j_h_color": (
                magnitudes["j"] - magnitudes["h"]
                if magnitudes["j"] is not None and magnitudes["h"] is not None
                else None
            ),
            "flux_vis_psf_uJy": flux,
            "fluxerr_vis_psf_uJy": flux_error,
            **{
                f"flux_{band}_{multiple}fwhm_aper_uJy": (
                    aperture_fluxes[band, multiple]
                )
                for band in APERTURE_BANDS
                for multiple in APERTURE_FWHM_MULTIPLES
            },
            **{
                f"fluxerr_{band}_{multiple}fwhm_aper_uJy": (
                    aperture_errors[band, multiple]
                )
                for band in APERTURE_BANDS
                for multiple in APERTURE_FWHM_MULTIPLES
            },
            **{
                f"flux_{band}_aper_uJy": aperture_fluxes[band, 3]
                for band in APERTURE_BANDS
            },
            **{
                f"fluxerr_{band}_aper_uJy": aperture_errors[band, 3]
                for band in APERTURE_BANDS
            },
            "flux_detection_total_uJy": value(raw, "flux_detection_total"),
            "fluxerr_detection_total_uJy": value(
                raw, "fluxerr_detection_total",
            ),
            "flux_vis_sersic_uJy": value(raw, "flux_vis_sersic"),
            "fluxerr_vis_sersic_uJy": value(raw, "fluxerr_vis_sersic"),
            "vis_det": value(raw, "vis_det"),
            "det_quality_flag": value(raw, "det_quality_flag"),
            "vis_snr": signal_to_noise(flux, flux_error),
            **{
                f"aper_{band}_snr": signal_to_noise(
                    aperture_fluxes[band, 3], aperture_errors[band, 3]
                )
                for band in APERTURE_BANDS
            },
            "point_like_prob": value(raw, "point_like_prob"),
            "extended_prob": value(raw, "extended_prob"),
            "spurious_prob": value(raw, "spurious_prob"),
            "blended_prob": value(raw, "blended_prob"),
            "segmentation_area": value(raw, "segmentation_area"),
            "semimajor_axis": value(raw, "semimajor_axis"),
            "ellipticity": value(raw, "ellipticity"),
            "kron_radius": value(raw, "kron_radius"),
            "fwhm": value(raw, "fwhm"),
            "mu_max": value(raw, "mu_max"),
            "mumax_minus_mag": value(raw, "mumax_minus_mag"),
            "gal_ebv": value(raw, "gal_ebv"),
            "gaia_match_quality": value(raw, "gaia_match_quality"),
            "gaia_matched": 1.0 if gaia_id is not None else 0.0,
            "deblended": (
                1.0 if value(raw, "deblended_flag") == 1 else 0.0
            ),
            **{
                cache_name: value(raw, cache_name)
                for cache_name in EUCLID_MER_STUDY_COLUMNS
            },
            **{
                cache_name: value(raw, cache_name)
                for cache_name in EUCLID_MORPHOLOGY_STUDY_COLUMNS
            },
            "phz_star_prob": value(raw, "phz_star_prob"),
            "phz_gal_prob": value(raw, "phz_gal_prob"),
            "phz_qso_prob": value(raw, "phz_qso_prob"),
            "phz_classification": value(raw, "phz_classification"),
            "phz_median": value(raw, "phz_median"),
            "phz_mode_1": value(raw, "phz_mode_1"),
            "phz_mode_1_area": value(raw, "phz_mode_1_area"),
            "phz_mode_2": value(raw, "phz_mode_2"),
            "phz_mode_2_area": value(raw, "phz_mode_2_area"),
            "phz_flags": value(raw, "phz_flags"),
            "phz_pdf_valid": 1.0 if rebinned_pdf is not None else 0.0,
            "phz_pdf_retained_mass": (
                retained_pdf_mass if rebinned_pdf is not None else None
            ),
            "phz_phys_flags": value(raw, "phz_phys_flags"),
            "phz_phys_quality_flag": value(raw, "phz_phys_quality_flag"),
            "phz_pp_median_redshift": value(
                raw, "phz_pp_median_redshift"
            ),
            "phz_pp_redshift_p16": redshift_interval[0],
            "phz_pp_redshift_p84": redshift_interval[1],
            "phz_pp_median_stellarmass": value(
                raw, "phz_pp_median_stellarmass"
            ),
            "phz_pp_stellarmass_p16": mass_interval[0],
            "phz_pp_stellarmass_p84": mass_interval[1],
            "phz_pp_median_sfr": value(raw, "phz_pp_median_sfr"),
            "phz_pp_sfr_p16": sfr_interval[0],
            "phz_pp_sfr_p84": sfr_interval[1],
            "phz_pp_median_sfhage": value(raw, "phz_pp_median_sfhage"),
            "phz_pp_sfhage_p16": age_interval[0],
            "phz_pp_sfhage_p84": age_interval[1],
            "phz_pp_median_mu": value(raw, "phz_pp_median_mu"),
            "phz_pp_mu_p16": u_interval[0],
            "phz_pp_mu_p84": u_interval[1],
            "phz_pp_median_mv": value(raw, "phz_pp_median_mv"),
            "phz_pp_mv_p16": v_interval[0],
            "phz_pp_mv_p84": v_interval[1],
            "phz_pp_median_mj": value(raw, "phz_pp_median_mj"),
            "phz_pp_mj_p16": j_interval[0],
            "phz_pp_mj_p84": j_interval[1],
            "phz_pp_median_mvis": value(raw, "phz_pp_median_mvis"),
            "phz_pp_mvis_p16": vis_interval[0],
            "phz_pp_mvis_p84": vis_interval[1],
        })

    usable_nonstellar = sum(
        row["type"] != "star" and row.get("mag_vis") is not None
        for row in rows
    )
    if _require_nonstellar and not usable_nonstellar:
        raise ValueError(
            "The Euclid archive returned no usable nonstellar sources for "
            f"the cone at ({ra:g}, {dec:g}). The previous population cache "
            "was preserved."
        )

    out = _catalog_path or euclid_catalog_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    columns = [
        "object_id", "gaia_id", "type", "ra", "dec",
        *[
            key for key in _PARAM_META if key not in {
                "objects_per_field", "flux_vis_e", "z", "re_arcsec",
                "logmass", "mass_scale",
            }
        ],
        *EUCLID_MER_STUDY_COLUMNS,
        *EUCLID_MORPHOLOGY_STUDY_COLUMNS,
    ]
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    phz_out = _phz_pdf_path or out.with_name("euclid_population_phz_pdf.npz")
    phz_digest = _write_phz_pdf_cache(
        phz_out, pdf_object_ids, pdf_probability,
    )
    os.replace(temporary, out)
    phz_coverage = _phz_coverage(rows)

    meta = {
        "catalog_version": CATALOG_VERSION,
        "ra": float(ra),
        "dec": float(dec),
        "radius_arcmin": float(radius_arcmin),
        "area_arcmin2": math.pi * float(radius_arcmin) ** 2,
        "rows": len(rows),
        "limit": int(limit),
        "limit_reached": len(rows) >= int(limit),
        "counts": {
            kind: sum(row["type"] == kind for row in rows)
            for kind in ("star", "galaxy", "unknown")
        },
        "classification": (
            "POINT_LIKE_PROB is fractional stellar membership; galaxy weight "
            "is 1 − POINT_LIKE_PROB; invalid probabilities are excluded"
        ),
        "classification_note": (
            "Euclid documents the point-like selector as high-purity but "
            "low-completeness; unknown rows must not be counted as galaxies."
        ),
        "photometry": _PHOTOMETRY_NOTE,
        "study_schema": {
            "release": release.name,
            "mer_table": release.table("mer"),
            "morphology_table": release.table("morph"),
            "mer_columns": dict(EUCLID_MER_STUDY_COLUMNS),
            "morphology_columns": dict(EUCLID_MORPHOLOGY_STUDY_COLUMNS),
            "missing_values": "retained as empty CSV cells",
        },
        "probability_coverage": {
            "field": "point_like_prob",
            "valid_rows": sum(
                _finite(row.get("point_like_prob")) is not None
                and 0.0 <= float(row["point_like_prob"]) <= 1.0
                for row in rows
            ),
            "missing_or_invalid_rows": sum(
                _finite(row.get("point_like_prob")) is None
                or not 0.0 <= float(row["point_like_prob"]) <= 1.0
                for row in rows
            ),
        },
        "phz_pdf_cache": str(phz_out),
        "phz_pdf_sha256": phz_digest,
        "phz_pdf_rows": len(pdf_object_ids),
        "phz_coverage": phz_coverage,
        "phz_quality": {
            "classification_gate": phz_coverage["classification_fraction"] >= 0.90,
            "redshift_pdf_gate": phz_coverage["valid_pdf_fraction"] >= 0.80,
            "all_retained_pdfs_normalized": True,
        },
    }
    _write_json(_meta_path or euclid_catalog_meta_path(), meta)
    return meta


def _launch_population_query(
    query: str, relogin: Callable[[], bool] | None,
) -> Any:
    """Run one population query; its result table (raises, never ``None``)."""
    job = Euclid.launch_job_async(query)
    if job is None and relogin is not None:
        try:
            session_refreshed = relogin()
        except Exception:  # noqa: BLE001 - the archive error is surfaced below
            session_refreshed = False
        if session_refreshed:
            job = Euclid.launch_job_async(query)
    if job is None:
        raise RuntimeError(
            "The Euclid archive query failed before returning a job. "
            "The previous population cache was preserved."
        )
    results = job.get_results()
    if results is None:
        raise RuntimeError(
            "The Euclid archive query returned no result table. "
            "The previous population cache was preserved."
        )
    return results


#: ESA table kind behind each joined alias of the population query.
_JOINED_ALIAS_KINDS = {
    "morph": "morph", "cls": "phz_class", "pz": "photo_z", "phys": "phys",
}


def _outer_join_in_parts(
    release: Any,
    select_sql: str,
    where_sql: str,
    limit: int,
    relogin: Callable[[], bool] | None,
) -> Any:
    """The four-way LEFT OUTER JOIN, done client-side.

    ESA's DR1 tables time out (HTTP 500 after ~60 s) on any cone query with a
    LEFT OUTER JOIN, while INNER joins answer in seconds. So: one MER-only
    query, then one INNER join per joined table on the same cone and cuts,
    left-joined here on ``object_id``. Every query takes the same ``TOP``
    rows ordered by ``object_id``, so each inner part covers every matched id
    of the MER rows; MER rows with no partner keep masked values, exactly as
    the server-side outer join would give them.
    """
    by_alias: dict[str, list[str]] = {}
    for item in (part.strip() for part in select_sql.split(",")):
        if item:
            by_alias.setdefault(item.split(".", 1)[0], []).append(item)
    mer = release.table("mer")
    combined = _launch_population_query(
        f"SELECT TOP {limit} {', '.join(by_alias.pop('mer'))} "
        f"FROM {mer} AS mer WHERE {where_sql} ORDER BY mer.object_id",
        relogin,
    )
    for alias, columns in by_alias.items():
        part = _launch_population_query(
            f"SELECT TOP {limit} mer.object_id, {', '.join(columns)} "
            f"FROM {mer} AS mer JOIN "
            f"{release.table(_JOINED_ALIAS_KINDS[alias])} AS {alias} "
            f"ON mer.object_id = {alias}.object_id "
            f"WHERE {where_sql} ORDER BY mer.object_id",
            relogin,
        )
        combined = astropy_table.join(
            combined, part, keys="object_id", join_type="left",
        )
    return combined


def select_star_cone_centers(
    *,
    count: int = 6,
    radius_arcmin: float = DEFAULT_CONE_RADIUS_ARCMIN,
    stars_csv: str | Path | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Randomly select non-overlapping, archive-known positions from stars.csv."""
    path = Path(stars_csv or Path(Config.DATA_DIR) / "euclid_stars" / "stars.csv")
    candidates: list[dict[str, Any]] = []
    seen_positions: set[tuple[float, float]] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                candidate = {
                    "star_id": str(row["id"]),
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "magnitude": float(row["magnitude"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
            position = (candidate["ra"], candidate["dec"])
            if position not in seen_positions:
                seen_positions.add(position)
                candidates.append(candidate)
    if not candidates:
        raise ValueError(f"No usable star positions in {path}")
    requested = int(count)
    if requested < 1:
        raise ValueError("count must be at least 1")
    if requested > len(candidates):
        raise ValueError(
            f"Requested {requested} cones but only {len(candidates)} "
            "unique star positions are available"
        )
    shuffled = list(candidates)
    random.Random(seed).shuffle(shuffled)

    def separation(a: dict[str, Any], b: dict[str, Any]) -> float:
        ra1, ra2 = math.radians(a["ra"]), math.radians(b["ra"])
        d1, d2 = math.radians(a["dec"]), math.radians(b["dec"])
        cosine = (
            math.sin(d1) * math.sin(d2)
            + math.cos(d1) * math.cos(d2) * math.cos(ra1 - ra2)
        )
        return math.degrees(
            math.acos(max(-1.0, min(1.0, cosine)))
        ) * 60.0

    minimum_separation = 2.0 * float(radius_arcmin)
    chosen: list[dict[str, Any]] = []
    for candidate in shuffled:
        if all(
            separation(candidate, previous) >= minimum_separation
            for previous in chosen
        ):
            chosen.append(candidate)
            if len(chosen) == requested:
                break
    if len(chosen) < requested:
        raise ValueError(
            f"Only {len(chosen)} non-overlapping cones of radius "
            f"{radius_arcmin:g} arcmin fit around the saved star positions"
        )
    return chosen


def query_euclid_population_multi(
    *, count: int = 6, radius_arcmin: float = DEFAULT_CONE_RADIUS_ARCMIN,
    selection_seed: int | None = None,
    centers: list[dict[str, Any]] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    relogin: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Query star-centred cones, deduplicate, and cache one census.

    ``centers`` is used by the schema-refresh path so that a failed refresh
    never silently changes the footprint being compared.
    """
    if centers is None:
        if selection_seed is None:
            selection_seed = random.SystemRandom().getrandbits(64)
        centers = select_star_cone_centers(
            count=count,
            radius_arcmin=radius_arcmin,
            seed=selection_seed,
        )
    else:
        centers = [
            {
                **center,
                "ra": float(center["ra"]),
                "dec": float(center["dec"]),
            }
            for center in centers
        ]
        if not centers:
            raise ValueError("same-footprint refresh has no saved centers")
        count = len(centers)
    combined: dict[str, dict[str, Any]] = {}
    combined_pdf: dict[str, np.ndarray] = {}
    cone_meta: list[dict[str, Any]] = []
    out = euclid_catalog_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".euclid_population.", dir=out.parent,
    ) as temporary_dir:
        cone_catalog = Path(temporary_dir) / "cone.csv"
        cone_meta_path = Path(temporary_dir) / "cone.json"
        cone_phz_path = Path(temporary_dir) / "cone_phz.npz"
        for index, center in enumerate(centers):
            if progress:
                progress(
                    index, len(centers),
                    f"Euclid cone {index + 1}/{len(centers)}",
                )
            meta = query_euclid_population(
                center["ra"], center["dec"], radius_arcmin,
                relogin=relogin,
                _catalog_path=cone_catalog,
                _meta_path=cone_meta_path,
                _phz_pdf_path=cone_phz_path,
                _require_nonstellar=False,
            )
            with cone_catalog.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    row["cone_index"] = index
                    combined.setdefault(str(row["object_id"]), row)
            cone_phz = read_phz_pdf_cache(cone_phz_path)
            for object_id, probability in zip(
                cone_phz["object_id"], cone_phz["probability"], strict=True,
            ):
                combined_pdf.setdefault(str(object_id), probability)
            cone_meta.append({**center, "rows": meta["rows"]})

    rows = list(combined.values())
    if not any(
        row.get("type") != "star" and _finite(row.get("mag_vis")) is not None
        for row in rows
    ):
        raise ValueError(
            "The Euclid cones contained no usable nonstellar sources. "
            "The previous population cache was preserved."
        )
    temporary = out.with_suffix(".tmp")
    columns = list(rows[0]) if rows else ["object_id", "cone_index"]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    pdf_ids = [
        str(row["object_id"]) for row in rows
        if str(row["object_id"]) in combined_pdf
    ]
    phz_out = out.with_name("euclid_population_phz_pdf.npz")
    phz_digest = _write_phz_pdf_cache(
        phz_out, pdf_ids,
        [combined_pdf[object_id] for object_id in pdf_ids],
    )
    os.replace(temporary, out)
    phz_coverage = _phz_coverage(rows)
    meta = {
        "catalog_version": CATALOG_VERSION,
        "cone_count": len(centers),
        "cones": cone_meta,
        "selection_method": "random saved stars without replacement",
        "selection_seed": int(selection_seed) if selection_seed is not None else None,
        "minimum_center_separation_arcmin": 2.0 * float(radius_arcmin),
        "radius_arcmin": float(radius_arcmin),
        "area_arcmin2": len(centers) * math.pi * float(radius_arcmin) ** 2,
        "rows": len(rows),
        "counts": {
            kind: sum(row.get("type") == kind for row in rows)
            for kind in ("star", "galaxy", "unknown")
        },
        "classification": (
            "POINT_LIKE_PROB is fractional stellar membership; galaxy weight "
            "is 1 − POINT_LIKE_PROB; invalid probabilities are excluded"
        ),
        "classification_note": (
            "Aggregated from random non-overlapping cones centred on locally "
            "saved Euclid stars; object_id duplicates are removed."
        ),
        "photometry": _PHOTOMETRY_NOTE,
        "probability_coverage": {
            "field": "point_like_prob",
            "valid_rows": sum(
                _finite(row.get("point_like_prob")) is not None
                and 0.0 <= float(row["point_like_prob"]) <= 1.0
                for row in rows
            ),
            "missing_or_invalid_rows": sum(
                _finite(row.get("point_like_prob")) is None
                or not 0.0 <= float(row["point_like_prob"]) <= 1.0
                for row in rows
            ),
        },
        "phz_pdf_cache": str(phz_out),
        "phz_pdf_sha256": phz_digest,
        "phz_pdf_rows": len(pdf_ids),
        "phz_coverage": phz_coverage,
        "phz_quality": {
            "classification_gate": phz_coverage["classification_fraction"] >= 0.90,
            "redshift_pdf_gate": phz_coverage["valid_pdf_fraction"] >= 0.80,
            "all_retained_pdfs_normalized": True,
        },
    }
    _write_json(euclid_catalog_meta_path(), meta)
    if progress:
        progress(len(centers), len(centers), "Euclid cones cached")
    return meta


def refresh_cached_euclid_population_multi(
    *, progress: Callable[[int, int, str], None] | None = None,
    relogin: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Refresh raw Euclid photometry at the exact saved cone centers."""
    saved = _read_json(euclid_catalog_meta_path())
    if not saved or not saved.get("cones"):
        raise ValueError("no saved multi-cone footprint is available")
    centers = list(saved["cones"])
    radius = float(saved.get("radius_arcmin") or 0.0)
    if radius <= 0.0:
        raise ValueError("saved cone metadata has no valid radius")
    return query_euclid_population_multi(
        count=len(centers),
        radius_arcmin=radius,
        selection_seed=saved.get("selection_seed"),
        centers=centers,
        progress=progress,
        relogin=relogin,
    )
