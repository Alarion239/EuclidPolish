"""The archive queries of the census: MER sources with their morphology, class and redshift."""

from __future__ import annotations

from typing import Any

from astropy import table as astropy_table

from euclid_polish_lab.population.archive import Relogin, launch
from euclid_polish_lab.population.census.columns import (
    APERTURE_BANDS,
    APERTURE_FWHM_MULTIPLES,
    EUCLID_MER_STUDY_COLUMNS,
    EUCLID_MORPHOLOGY_STUDY_COLUMNS,
)
from euclid_polish_lab.sky.observation.calibration_release import CalibrationRelease, active_release

MAX_CATALOG_ROWS = 50_000

#: Archive table behind each joined alias of the population query.
_JOINED_ALIAS_KINDS = {
    "morph": "morph", "cls": "phz_class", "pz": "photo_z", "phys": "phys",
}


def query_cone(ra: float, dec: float, radius_arcmin: float, *,
               limit: int = MAX_CATALOG_ROWS, relogin: Relogin | None = None) -> Any:
    """The clean MER sources in one cone; the columns of a joined table without a match are masked."""
    release = active_release()
    selected, condition = _selected_columns(), _cone_condition(ra, dec, radius_arcmin)
    if release.split_outer_joins:
        return _outer_join_in_parts(release, selected, condition, int(limit), relogin)
    return _launch_population_query(f"""
    SELECT TOP {int(limit)}
        {selected}
    FROM {release.table('mer')} AS mer
    LEFT OUTER JOIN {release.table('morph')} AS morph
      ON mer.object_id = morph.object_id
    LEFT OUTER JOIN {release.table('phz_class')} AS cls
      ON mer.object_id = cls.object_id
    LEFT OUTER JOIN {release.table('photo_z')} AS pz
      ON mer.object_id = pz.object_id
    LEFT OUTER JOIN {release.table('phys')} AS phys
      ON mer.object_id = phys.object_id
    WHERE {condition}""", relogin)


def _selected_columns() -> str:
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
    return f"""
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


def _cone_condition(ra: float, dec: float, radius_arcmin: float) -> str:
    return f"""CONTAINS(
        POINT('ICRS', mer.right_ascension, mer.declination),
        CIRCLE('ICRS', {float(ra)}, {float(dec)}, {radius_arcmin / 60.0})
    ) = 1
      AND mer.det_quality_flag = 0
      AND mer.flag_vis = 0
      AND (mer.spurious_flag IS NULL OR mer.spurious_flag = 0)
      AND mer.flux_vis_psf IS NOT NULL
      AND mer.flux_vis_psf > 0
    """


def _launch_population_query(query: str, relogin: Relogin | None) -> Any:
    """Run one population query; its result table (raises, never ``None``)."""
    job = launch(query, relogin)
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


def _outer_join_in_parts(
    release: CalibrationRelease,
    select_sql: str,
    where_sql: str,
    limit: int,
    relogin: Relogin | None,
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
