"""How much of the census has a class, a redshift PDF and usable physical parameters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from euclid_polish.io.tolerant import finite

#: Limit of the galaxies that the redshift and color fits read.
_FAINT_LIMIT = 24.5
#: A specific star-formation rate (log10 per year) at this value is the edge of the PHZ template grid.
_SPECIFIC_SFR_LIMIT = -8.2
_PHYSICAL_VALUES = (
    "phz_pp_median_stellarmass", "phz_pp_median_sfr", "phz_pp_median_sfhage",
    "phz_pp_stellarmass_p16", "phz_pp_stellarmass_p84",
    "phz_pp_sfr_p16", "phz_pp_sfr_p84",
    "phz_pp_sfhage_p16", "phz_pp_sfhage_p84",
)


def probability(row: Mapping[str, Any], name: str) -> float | None:
    """A column that is a probability; ``None`` when it is absent or outside 0 to 1."""
    value = finite(row.get(name))
    return value if value is not None and 0.0 <= value <= 1.0 else None


def point_probability_coverage(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Number of sources with and without a usable point-like probability."""
    known = [probability(row, "point_like_prob") is not None for row in rows]
    return {
        "field": "point_like_prob",
        "valid_rows": sum(known),
        "missing_or_invalid_rows": len(known) - sum(known),
    }


def redshift_coverage(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Galaxy weight of the bright sources, and the shares with a class, a PDF and physical parameters."""
    eligible = classified = galaxy = with_pdf = physical = qso_overlap = pathological = 0.0
    for row in rows:
        magnitude = finite(row.get("mag_vis"))
        point = probability(row, "point_like_prob")
        if magnitude is None or magnitude >= _FAINT_LIMIT or point is None:
            continue
        eligible += 1.0 - point
        weight = probability(row, "phz_gal_prob")
        if weight is None:
            continue
        classified += 1.0 - point
        galaxy += weight
        if finite(row.get("phz_pdf_valid")) == 1.0:
            with_pdf += weight
        qso = probability(row, "phz_qso_prob")
        if qso is not None:
            qso_overlap += weight * qso
        specific_sfr = _specific_sfr(row)
        if specific_sfr is None:
            continue
        if specific_sfr >= _SPECIFIC_SFR_LIMIT:
            pathological += weight
        else:
            physical += weight
    return {
        "eligible_mer_galaxy_weight": eligible,
        "classification_covered_mer_weight": classified,
        "classification_fraction": _share(classified, eligible),
        "phz_galaxy_weight": galaxy,
        "valid_pdf_galaxy_weight": with_pdf,
        "valid_pdf_fraction": _share(with_pdf, galaxy),
        "valid_physical_galaxy_weight": physical,
        "valid_physical_fraction": _share(physical, galaxy),
        "pathological_ssfr_weight": pathological,
        "qso_overlap_weight": qso_overlap,
        "qso_overlap_fraction": _share(qso_overlap, galaxy),
    }


def _specific_sfr(row: Mapping[str, Any]) -> float | None:
    """log10 of the star-formation rate per mass; ``None`` when the PHZ solution is flagged or incomplete."""
    values = [finite(row.get(name)) for name in _PHYSICAL_VALUES]
    flagged = finite(row.get("phz_phys_flags")) != 0.0 or finite(row.get("phz_phys_quality_flag")) != 0.0
    mass, sfr = values[0], values[1]
    if flagged or mass is None or sfr is None or None in values:
        return None
    return sfr - mass


def _share(part: float, whole: float) -> float:
    return part / whole if whole > 0.0 else 0.0
