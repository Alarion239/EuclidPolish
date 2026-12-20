"""A sample of Euclid stars per VIS magnitude for the stellar colors, and the Gaia stars of the same fields.

The sample only calibrates colors; the density of stars comes from
:mod:`euclid_polish.population.survey.star_counts`. No Gaia match is required: the Gaia DR3 stars serve only
to check the slope of the counts.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

from pyvo import dal as pyvo_dal

from euclid_polish.config import Config
from euclid_polish.io.atomic import temporary_sibling
from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish.population.survey.archive import (
    Progress,
    Relogin,
    identifier,
    magnitude_range,
    number,
    query_table,
)
from euclid_polish.sky.observation.calibration_release import (
    COLOR_FIELD_RADIUS_DEG,
    active_release,
    population_dir,
)
from euclid_polish.sky.observation.q1_fields import Q1_FIELDS

Q1_STELLAR_COLOR_SAMPLE_VERSION = 2
Q1_STELLAR_COLOR_MAG_BIN_WIDTH = 0.5
Q1_STELLAR_COLOR_ROWS_PER_BIN = 500
Q1_STELLAR_COLOR_FIELD_RADIUS_DEG = COLOR_FIELD_RADIUS_DEG
Q1_STELLAR_COLOR_FIELDS = tuple((f.ra, f.dec, f.name) for f in Q1_FIELDS)
GAIA_TAP_PROVIDER = "ARI Gaia TAP"
GAIA_TAP_URL = "https://gaia.ari.uni-heidelberg.de/tap"
GAIA_SYNC_MAXREC = 10_000
#: IRSA mirrors the Q1 MER and PHZ catalogs with the values of the ESA archive to float precision, so the
#: colors come from there while the ESA archive is down.
IRSA_TAP_SYNC = "https://irsa.ipac.caltech.edu/TAP/sync"
IRSA_TIMEOUT_S = 600
_COLOR_COLUMNS = """mer.object_id, mer.point_like_prob,
        mer.flux_vis_psf, mer.fluxerr_vis_psf,
        mer.flux_vis_3fwhm_aper, mer.fluxerr_vis_3fwhm_aper,
        mer.flux_y_3fwhm_aper, mer.fluxerr_y_3fwhm_aper,
        mer.flux_j_3fwhm_aper, mer.fluxerr_j_3fwhm_aper,
        mer.flux_h_3fwhm_aper, mer.fluxerr_h_3fwhm_aper,
        cls.phz_star_prob"""
_MAGNITUDE_COLUMN = {"vis": "mag_vis", "y": "mag_y_e", "j": "mag_j_e", "h": "mag_h_e"}
_EUCLID_TABLE_COLUMNS = [
    "object_id", "type", "point_like_prob", "phz_star_prob",
    "mag_vis_psf", "flux_vis_psf_uJy", "fluxerr_vis_psf_uJy",
    *_MAGNITUDE_COLUMN.values(),
    *(f"{quantity}_{band}_aper_uJy" for band in _MAGNITUDE_COLUMN for quantity in ("flux", "fluxerr")),
]
#: Column of the Gaia table: column of the Gaia archive.
_GAIA_COLUMNS = {
    "ra": "ra",
    "dec": "dec",
    "g_mag": "phot_g_mean_mag",
    "bp_mag": "phot_bp_mean_mag",
    "rp_mag": "phot_rp_mean_mag",
    "g_flux": "phot_g_mean_flux",
    "g_flux_error": "phot_g_mean_flux_error",
    "bp_flux": "phot_bp_mean_flux",
    "bp_flux_error": "phot_bp_mean_flux_error",
    "rp_flux": "phot_rp_mean_flux",
    "rp_flux_error": "phot_rp_mean_flux_error",
    "bp_rp": "bp_rp",
    "temperature_k": "teff_gspphot",
    "extinction_g_mag": "ag_gspphot",
}
_GAIA_TABLE_COLUMNS = ["source_id", "field_index", *_GAIA_COLUMNS, "central_selected_star"]


def stellar_color_fields() -> tuple[tuple[float, float, str], ...]:
    """``(ra, dec, name)`` of the color fields of the active release.

    Q1: the centers of the three deep fields. DR1: cones on the first sample tiles.
    """
    return active_release().color_fields


def q1_stellar_color_catalog_path() -> Path:
    """Table of the Euclid stars."""
    return population_dir() / "q1_stellar_color_sample.csv"


def q1_stellar_color_meta_path() -> Path:
    """Description of the Euclid stars."""
    return q1_stellar_color_catalog_path().with_suffix(".meta.json")


def q1_gaia_color_catalog_path() -> Path:
    """Table of the Gaia stars."""
    return population_dir() / "gaia_population.csv"


def q1_gaia_color_meta_path() -> Path:
    """Description of the Gaia stars."""
    return q1_gaia_color_catalog_path().with_suffix(".meta.json")


def _euclid_color_query(lower: float, upper: float) -> str:
    cones = "\n        OR ".join(
        "CONTAINS(POINT('ICRS', mer.right_ascension, mer.declination), "
        f"CIRCLE('ICRS', {ra}, {dec}, {Q1_STELLAR_COLOR_FIELD_RADIUS_DEG})) = 1"
        for ra, dec, _name in stellar_color_fields()
    )
    return f"""
    SELECT TOP {Q1_STELLAR_COLOR_ROWS_PER_BIN}
        {_COLOR_COLUMNS}
    FROM {active_release().table('mer')} AS mer
    LEFT OUTER JOIN {active_release().table('phz_class')} AS cls
      ON mer.object_id = cls.object_id
    WHERE (
        {cones}
      )
      AND {magnitude_range('flux_vis_psf', lower, upper)}
      AND mer.point_like_prob >= 0.9
      AND mer.point_like_prob <= 1.0
    ORDER BY mer.object_id
    """


def _irsa_color_query(lower: float, upper: float, ra: float, dec: float) -> str:
    """The query of :func:`_euclid_color_query` for the tables of IRSA and one field.

    IRSA rejects conditions that join several cones with OR, so each field is its own query. The first rows by
    object id of each field contain the first rows of all fields together, so :func:`_irsa_stars` selects the
    same stars as the ESA query.
    """
    return f"""
    SELECT TOP {Q1_STELLAR_COLOR_ROWS_PER_BIN}
        {_COLOR_COLUMNS}
    FROM {active_release().irsa_tables['mer']} AS mer
    LEFT OUTER JOIN {active_release().irsa_tables['phz_class']} AS cls
      ON mer.object_id = cls.object_id
    WHERE CONTAINS(POINT('ICRS', mer.ra, mer.dec),
                   CIRCLE('ICRS', {ra}, {dec}, {Q1_STELLAR_COLOR_FIELD_RADIUS_DEG})) = 1
      AND {magnitude_range('flux_vis_psf', lower, upper)}
      AND mer.point_like_prob >= 0.9
      AND mer.point_like_prob <= 1.0
    ORDER BY mer.object_id
    """


def _query_irsa(query: str) -> list[dict[str, str]]:
    """Rows of a synchronous IRSA query, with the values as text."""
    data = urlencode({
        "QUERY": query, "LANG": "ADQL", "FORMAT": "csv", "REQUEST": "doQuery",
    }).encode()
    with urlopen(IRSA_TAP_SYNC, data=data, timeout=IRSA_TIMEOUT_S) as response:
        text = response.read().decode("utf-8")
    if text.lstrip().startswith("<"):
        # IRSA reports an error in the query as a VOTable, not as an HTTP status.
        raise RuntimeError(f"IRSA rejected the query: {text[:300]}")
    return list(csv.DictReader(io.StringIO(text)))


def _irsa_stars(lower: float, upper: float) -> list[dict[str, str]]:
    stars: dict[str, dict[str, str]] = {}
    for ra, dec, _name in stellar_color_fields():
        for row in _query_irsa(_irsa_color_query(lower, upper, ra, dec)):
            stars[identifier(row, "object_id")] = row
    ordered = sorted((key for key in stars if key), key=int)
    return [stars[key] for key in ordered[:Q1_STELLAR_COLOR_ROWS_PER_BIN]]


def _bracket_stars(lower: float, upper: float, relogin: Relogin | None) -> tuple[Any, str]:
    """The stars between two magnitudes, and the archive that gave them."""
    try:
        return query_table(_euclid_color_query(lower, upper), "stellar-colour", relogin), "ESA"
    except Exception as esa_error:  # noqa: BLE001 - IRSA holds the same tables
        try:
            return _irsa_stars(lower, upper), "IRSA"
        except Exception as irsa_error:  # noqa: BLE001 - the message names both failures
            raise RuntimeError(
                f"Q1 stellar-colour query failed on both archives: "
                f"ESA: {esa_error}; IRSA: {irsa_error}"
            ) from irsa_error


def _ab_magnitude(flux_ujy: float | None) -> float | None:
    return float(uJy_to_ab_mag(flux_ujy)) if flux_ujy is not None and flux_ujy > 0.0 else None


def _euclid_star(row: Any) -> dict[str, Any]:
    psf_flux = number(row, "flux_vis_psf")
    star: dict[str, Any] = {
        "object_id": identifier(row, "object_id"),
        "type": "star",
        "point_like_prob": number(row, "point_like_prob"),
        "phz_star_prob": number(row, "phz_star_prob"),
        "flux_vis_psf_uJy": psf_flux,
        "fluxerr_vis_psf_uJy": number(row, "fluxerr_vis_psf"),
        "mag_vis_psf": _ab_magnitude(psf_flux),
    }
    for band, magnitude_column in _MAGNITUDE_COLUMN.items():
        flux = number(row, f"flux_{band}_3fwhm_aper")
        star[f"flux_{band}_aper_uJy"] = flux
        star[f"fluxerr_{band}_aper_uJy"] = number(row, f"fluxerr_{band}_3fwhm_aper")
        star[magnitude_column] = _ab_magnitude(flux)
    return star


def _gaia_query(ra: float, dec: float) -> str:
    return f"""
    SELECT source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag,
           phot_rp_mean_mag, phot_g_mean_flux, phot_g_mean_flux_error,
           phot_bp_mean_flux, phot_bp_mean_flux_error,
           phot_rp_mean_flux, phot_rp_mean_flux_error,
           bp_rp, teff_gspphot, ag_gspphot
    FROM gaiadr3.gaia_source
    WHERE CONTAINS(
      POINT('ICRS', ra, dec),
      CIRCLE('ICRS', {ra}, {dec}, {Q1_STELLAR_COLOR_FIELD_RADIUS_DEG})
    ) = 1
      AND phot_g_mean_mag IS NOT NULL
    """


def _gaia_stars(service: Any, field_index: int, ra: float, dec: float, name: str) -> list[dict[str, Any]]:
    """The Gaia stars of one field."""
    result = service.run_sync(_gaia_query(ra, dec), maxrec=GAIA_SYNC_MAXREC)
    status = str(result.query_status or "").upper()
    if status != "OK":
        raise RuntimeError(
            f"{GAIA_TAP_PROVIDER} returned {status or 'no'} status "
            f"for {name}; refusing a possibly truncated colour cache"
        )
    return [
        {
            "source_id": source_id,
            "field_index": field_index,
            **{column: number(row, gaia_column) for column, gaia_column in _GAIA_COLUMNS.items()},
            "central_selected_star": 0,
        }
        for row in result if (source_id := identifier(row, "source_id"))
    ]


def _bracket_count() -> int:
    """Number of magnitude brackets, one Euclid query each."""
    bright, faint = float(Config.STAR_MAG_BRIGHT), float(Config.STAR_MAG_FAINT)
    count = int(round((faint - bright) / Q1_STELLAR_COLOR_MAG_BIN_WIDTH))
    if not math.isclose(bright + count * Q1_STELLAR_COLOR_MAG_BIN_WIDTH, faint, abs_tol=1e-9):
        raise ValueError("Stellar colour range must divide into 0.5-mag brackets")
    return count


def query_q1_stellar_color_sample(
    *,
    relogin: Relogin | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Query the Euclid stars of every magnitude bracket and the Gaia stars of every field, and save both.

    The four files are replaced together, after every query succeeded.

    Parameters
    ----------
    relogin : callable, optional
        Signs in to the ESA archive again after a refused query.
    progress : callable, optional
        Told the finished queries, all queries and the current step.

    Returns
    -------
    dict
        The descriptions of both samples, ``{"euclid": ..., "gaia": ...}``.
    """
    brackets, width = _bracket_count(), Q1_STELLAR_COLOR_MAG_BIN_WIDTH
    fields = stellar_color_fields()
    total = brackets + len(fields)
    tell = progress or (lambda _done, _total, _label: None)
    euclid: dict[str, dict[str, Any]] = {}
    archives: set[str] = set()
    for index in range(brackets):
        lower = float(Config.STAR_MAG_BRIGHT) + index * width
        upper = float(Config.STAR_MAG_BRIGHT) + (index + 1) * width
        tell(index, total, f"Q1 stellar colours {lower:g} <= VIS < {upper:g}")
        rows, archive = _bracket_stars(lower, upper, relogin)
        archives.add(archive)
        for row in rows:
            star = _euclid_star(row)
            if star["object_id"]:
                euclid[star["object_id"]] = star
    service = pyvo_dal.TAPService(GAIA_TAP_URL)
    gaia: dict[str, dict[str, Any]] = {}
    field_metadata = []
    for index, (ra, dec, name) in enumerate(fields):
        tell(brackets + index, total, f"Gaia DR3 counts · {name}")
        stars = _gaia_stars(service, index, ra, dec, name)
        gaia.update((star["source_id"], star) for star in stars)
        field_metadata.append({"name": name, "ra": ra, "dec": dec, "rows": len(stars)})

    common = _sample_description(field_metadata)
    euclid_meta = {
        **common,
        "catalog_version": Q1_STELLAR_COLOR_SAMPLE_VERSION,
        "rows": len(euclid),
        "archive": "+".join(sorted(archives)),
        "magnitude_bracket_width": width,
        "rows_per_bracket_limit": Q1_STELLAR_COLOR_ROWS_PER_BIN,
        "selection": (
            f"fixed {active_release().name.upper()} calibration fields; "
            "POINT_LIKE_PROB >= 0.9; "
            "stratified by VIS PSF magnitude; no Gaia match required"
        ),
    }
    gaia_meta = {
        **common,
        "gaia_table": "gaiadr3.gaia_source",
        "tap_provider": GAIA_TAP_PROVIDER,
        "tap_url": GAIA_TAP_URL,
        "query_mode": "sync",
        "sync_maxrec": GAIA_SYNC_MAXREC,
        "rows": len(gaia),
        "role": "star-count slope check only; never enters the colours",
    }
    _replace_together({
        q1_stellar_color_catalog_path(): _csv_text(_EUCLID_TABLE_COLUMNS, list(euclid.values())),
        q1_gaia_color_catalog_path(): _csv_text(_GAIA_TABLE_COLUMNS, list(gaia.values())),
        q1_stellar_color_meta_path(): json.dumps(euclid_meta, indent=2, sort_keys=True),
        q1_gaia_color_meta_path(): json.dumps(gaia_meta, indent=2, sort_keys=True),
    })
    tell(total, total, "Q1 stellar colour sample and Gaia cones cached")
    return {"euclid": euclid_meta, "gaia": gaia_meta}


def _sample_description(fields: list[dict[str, Any]]) -> dict[str, Any]:
    """What both samples have in common."""
    radius = Q1_STELLAR_COLOR_FIELD_RADIUS_DEG
    area_deg2 = len(fields) * math.pi * radius**2
    return {
        "release": active_release().name,
        "version": Q1_STELLAR_COLOR_SAMPLE_VERSION,
        "sampling_kind": "fixed_q1_magnitude_stratified_color_fields",
        "fields": fields,
        "field_count": len(fields),
        "radius_deg": radius,
        "radius_arcmin": 60.0 * radius,
        "area_deg2": area_deg2,
        "area_arcmin2": area_deg2 * 3600.0,
        "random_centres": False,
        "density_role": "none; Q1 0.1-mag brackets normalize the population",
    }


def _csv_text(columns: list[str], rows: list[dict[str, Any]]) -> str:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def _replace_together(texts: dict[Path, str]) -> None:
    """Write every file beside its target first, so that a failed write leaves all old files in place."""
    with contextlib.ExitStack() as written:
        files = []
        for target, text in texts.items():
            temporary = written.enter_context(temporary_sibling(target))
            temporary.write_text(text, encoding="utf-8", newline="")
            files.append((temporary, target))
        for temporary, target in files:
            os.replace(temporary, target)


def q1_stellar_color_query_count() -> int:
    """Number of queries of :func:`query_q1_stellar_color_sample`."""
    return _bracket_count() + len(stellar_color_fields())


def _is_current_description(payload: dict[str, Any]) -> bool:
    fields = len(stellar_color_fields())
    return (
        payload.get("version") == Q1_STELLAR_COLOR_SAMPLE_VERSION
        and payload.get("sampling_kind") == "fixed_q1_magnitude_stratified_color_fields"
        and payload.get("random_centres") is False
        and int(payload.get("field_count") or 0) == fields
        and len(payload.get("fields") or []) == fields
    )


def q1_stellar_color_sample_state() -> dict[str, Any]:
    """Whether both samples are saved, with their descriptions; an outdated sample counts as absent."""
    absent = {"cached": False, "euclid": None, "gaia": None}
    try:
        euclid = json.loads(q1_stellar_color_meta_path().read_text())
        gaia = json.loads(q1_gaia_color_meta_path().read_text())
    except (OSError, json.JSONDecodeError):
        return absent
    if not (_is_current_description(euclid) and _is_current_description(gaia)):
        return absent
    return {
        "cached": q1_stellar_color_catalog_path().is_file() and q1_gaia_color_catalog_path().is_file(),
        "euclid": euclid,
        "gaia": gaia,
    }
