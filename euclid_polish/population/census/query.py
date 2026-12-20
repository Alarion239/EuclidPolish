"""Queries of the Euclid census: MER sources with their morphology and redshifts."""

from __future__ import annotations

import csv
import math
import os
import random
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from astropy import table as astropy_table
from astroquery.esa.euclid import Euclid

from euclid_polish.io.tolerant import finite as _finite
from euclid_polish.io.tolerant import read_json
from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish.population.archive import number, write_artifact
from euclid_polish.population.census.columns import (
    APERTURE_BANDS,
    APERTURE_FWHM_MULTIPLES,
    EUCLID_MER_STUDY_COLUMNS,
    EUCLID_MORPHOLOGY_STUDY_COLUMNS,
    PARAMETER_LABELS,
)
from euclid_polish.population.census.cones import DEFAULT_CONE_RADIUS_ARCMIN, select_star_cone_centers
from euclid_polish.population.census.files import (
    CATALOG_VERSION,
    euclid_catalog_meta_path,
    euclid_catalog_path,
)
from euclid_polish.population.census.redshift_pdf import (
    PHZ_PDF_GRID,
    read_phz_pdf_cache,
    rebin_redshift_pdf,
    result_vector,
    write_phz_pdf_cache,
)
from euclid_polish.sky.observation.calibration_release import active_release

MAX_CATALOG_ROWS = 50_000
# What the cached census keeps. The multi-cone census concatenates the
# per-cone CSVs column for column, so one note describes both caches.
_PHOTOMETRY_NOTE = (
    "1, 2, 3, and 4 FWHM PSF-matched aperture fluxes/errors in VIS, "
    "Y, J, and H; legacy magnitudes and colours use 3 FWHM; VIS PSF, "
    "segmentation, detection-band Kron total, and four-band Sérsic "
    "fluxes are retained"
)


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
        return number(raw, key)

    def magnitude(flux: float | None) -> float | None:
        return float(uJy_to_ab_mag(flux)) if flux is not None and flux > 0 else None

    def signal_to_noise(flux: float | None,
                        error: float | None) -> float | None:
        return (
            flux / error
            if flux is not None and error is not None and error > 0 else None
        )

    def interval(raw: Any, key: str) -> tuple[float | None, float | None]:
        values = result_vector(raw, key, 2)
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
        rebinned_pdf, retained_pdf_mass = rebin_redshift_pdf(
            result_vector(raw, "phz_pdf", PHZ_PDF_GRID.size)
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
            key for key in PARAMETER_LABELS if key not in {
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
    phz_digest = write_phz_pdf_cache(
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
    write_artifact(_meta_path or euclid_catalog_meta_path(), meta)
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
    phz_digest = write_phz_pdf_cache(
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
    write_artifact(euclid_catalog_meta_path(), meta)
    if progress:
        progress(len(centers), len(centers), "Euclid cones cached")
    return meta


def refresh_cached_euclid_population_multi(
    *, progress: Callable[[int, int, str], None] | None = None,
    relogin: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Refresh raw Euclid photometry at the exact saved cone centers."""
    saved = read_json(euclid_catalog_meta_path())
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
